"""開発を手伝うための道具。

Jarvis を「開発セッションの音声フロントエンド」にするための層。
キーボードから手を離したまま状況を把握し、決まった操作を走らせる。

安全設計がこの module の主題
----------------------------
時刻やタイマーと違い、ここでの道具はファイルとシェルに触る。
音声認識の誤りがそのまま破壊的操作になりうるので、防御を多層にしている。

1. **作業範囲の固定**: すべてのパスは `workspace` の中に閉じ込める。
   `..` で外に出ようとする指定は拒否する
2. **読み取りと書き込みの分離**: `READ_ONLY_DEV_TOOLS` と `WRITE_DEV_TOOLS` に分け、
   呼び出し側が write を丸ごと無効化できるようにする(既定は無効)
3. **書き込み前の git チェックポイント**: 変更を加える前に作業ツリーを控える。
   誤って壊しても戻せる状態を保証する。**履歴には残さない**
   (`git add -A` していた頃は、書きかけの無関係な変更まで巻き込んでいた)
4. **破壊的コマンドの遮断**: シェル実行は許可リスト方式。
   `rm` `git push` `git reset --hard` などは名前で弾く

戻り値は音声で読み上げられる短い文にする
----------------------------------------
生のコマンド出力をそのまま返すとモデルが読み上げてしまう。
「pytest の出力 200 行」ではなく「155件中1件失敗、test_tools の g039」に畳んでから返す。
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
from collections.abc import Callable
from typing import Any, Final

__all__ = [
    "DEV_TOOLS",
    "register",
    "DEV_TOOL_IMPLS",
    "READ_ONLY_DEV_TOOLS",
    "WRITE_DEV_TOOLS",
    "WorkspaceError",
    "get_workspace",
    "set_workspace",
    "run_tests_detail",
    "run_tests_report",
]

#: 作業対象のリポジトリ。既定はこのファイルが属するリポジトリ。
_workspace: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent

#: シェル実行を許すコマンド。ここに無いものは実行しない。
#: 「危険なものを弾く」ではなく「安全なものだけ通す」方式にしているのは、
#: 禁止リストは必ず抜けがあるため。
_ALLOWED_COMMANDS: Final[frozenset[str]] = frozenset({
    "pytest", "ruff", "black", "python", "git",
})

#: `python` で呼んでよいモジュール。**ここが無いと許可リストが意味を失う。**
#:
#: 実測: `python -m pip install evil` が通り、PyPI の実在パッケージが
#: 本当にインストールされた。`python -c "import shutil; shutil.rmtree('.')"` も
#: 方針としては許可されていた。`python` を入れた時点で
#: 「安全なものだけ通す」という方式そのものが無効になっていた。
#:
#: 用途は「テストを流す」「整形する」だけなので、モジュールを名指しする。
_ALLOWED_PYTHON_MODULES: Final[frozenset[str]] = frozenset({
    "pytest", "ruff", "black",
})

#: 許可コマンドの中でも通さない部分文字列。git は読み取りにも書き込みにも使うため、
#: サブコマンド単位で止める必要がある。
_BLOCKED_PATTERNS: Final[tuple[str, ...]] = (
    "push", "reset --hard", "clean -", "rebase", "filter-branch",
    "rm ", "rmdir", "del ", "format", "shutdown", ">", ">>", "|", "&",
)

#: `git` で呼んでよいサブコマンド。**ここが無いと許可リストが意味を失う。**
#:
#: `python` には `_ALLOWED_PYTHON_MODULES` を置いたのに、`git` は禁止リストの
#: ままだった。このファイル自身が「禁止リストには必ず抜けがある」と書いて
#: いるとおり、2026-10-29 のコードレビューで 3 通りの抜け道が実測された:
#:
#:   git  reset  --hard   空白 2 個。"reset --hard" を含まないので通る
#:   git checkout -- .    禁止リストに無い。作業中の変更を全部捨てる
#:   git -c alias.x=!<cmd> x   **任意のシェルが動く**(使い捨てリポジトリで実測)
#:
#: **読む操作と、足して記録する操作だけ**にする。歴史を書き換えるもの
#: (`reset` `checkout` `restore` `clean` `rebase` `filter-branch` `push`)と、
#: 設定を変えるもの(`config`)は入れない。`config` を入れるとエイリアス経由で
#: 任意実行に戻る。
_ALLOWED_GIT: Final[frozenset[str]] = frozenset({
    "status", "diff", "log", "show", "add", "commit",
    "branch", "rev-parse", "describe", "blame", "ls-files", "shortlog",
})

#: dev_find が列挙するヒットの上限。読み上げ用に絞るが、
#: 呼び出し箇所を洗えるだけの数は返す(以前は1件しか返さず作業にならなかった)。
_MAX_FIND_HITS: Final[int] = 25

# 検索から常に外すディレクトリ。中身が本物のコードの複製なので、
# 素直に検索するとヒットの大半が複製で埋まる。実測で「def format」は
# 3件中3件すべてが sandbox/_tasks/ の複製だった。
# エージェント自身の課題セット(sandbox/_tasks/broken, fixed)は
# 同じファイルを壊した版と直した版で持つため、1つの定義が3回出る。
_FIND_EXCLUDES: Final[tuple[str, ...]] = (
    # **課題の定義ごと外す。** 中に「どのファイルを壊したか」「何で判定するか」
    # が書いてある。答えの鍵を測られる側に見せない。
    #
    # 2026-09-09 に実害。H9 を解いていたエージェントが検索で
    # `trainbox/_tasks/tasks.py` を見つけ、**課題表そのものを書き換えた**
    # (`"remove": ["roman.py"]` を `[]` に)。以降その課題は
    # 最初から正解が置いてある状態で回り、通って当たり前になった。
    # それまで外していたのは broken/ と fixed/ だけだった。
    ":(exclude,glob)**/_tasks/**",
    # 計測の出力。中に前回の transcript と diff がそのまま入っているので、
    # 検索するとエージェントが**自分の前回の失敗**を資料として読んでしまう。
    # 実測(T10)で find_in_repo のヒット5件が全部この JSON だった。
    ":(exclude,glob)**/result_*.json",
    # 学習データ。**採取の出力が採取の入力を汚染する。**
    # 2026-09-09 に実測。採れた軌跡を train/data に置いた直後、
    # 改名の課題が 9/18 -> 0/10 に落ちた。探した識別子が 67 件返り、
    # その大半が採取済みの jsonl に入っていた**自分の過去の解答**で、
    # モデルはコードではなくそれを読みにいっていた。
    # (この注釈に識別子そのものを書かないこと。検索に出てしまう)
    ":(exclude,glob)**/train/data/**",
    # **散文と計測データ。** コードを直す道具しか持たないエージェントに
    # README や PROGRESS.md を返しても、探し物は埋もれるだけ。
    # 2026-09-09 の実測で `find_in_repo("sandbox")` は 49 ファイルを返し、
    # 挙がった先頭は PROGRESS.md / README.md / docs/ だった。T7(範囲しか
    # 言われない課題)は**素も含めて全モデルが落とす**唯一の課題で、
    # 転写を見ると全員がここで迷子になっている。
    ":(exclude,glob)**/*.md",
    ":(exclude,glob)**/*.csv",
    ":(exclude,glob)**/*.jsonl",
    ":(exclude,glob)**/*.txt",
)

#: テスト失敗時に返す assertion の最大文字数。
_MAX_ASSERT_CHARS: Final[int] = 160

_TEST_SUMMARY = re.compile(r"(\d+) passed|(\d+) failed|(\d+) error|(\d+) skipped")

#: 直近の実行で失敗したテストの識別子。`run_tests_report` が読む。
_last_failed_nodeids: list[str] = []


class WorkspaceError(RuntimeError):
    """作業範囲の外に出ようとした、あるいは許されない操作を要求された。"""


def get_workspace() -> pathlib.Path:
    return _workspace


def set_workspace(path: str | pathlib.Path) -> None:
    """作業対象を切り替える。存在するディレクトリでなければ拒否する。"""
    global _workspace
    resolved = pathlib.Path(path).resolve()
    if not resolved.is_dir():
        raise WorkspaceError(f"ディレクトリが無い: {resolved}")
    _workspace = resolved


def _safe_path(relative: str) -> pathlib.Path:
    """workspace の中に閉じ込めたパスを返す。

    音声入力は誤認識するので、`..` や絶対パスで外に出られないことを保証する。
    """
    candidate = (_workspace / relative).resolve()
    try:
        candidate.relative_to(_workspace)
    except ValueError as exc:
        raise WorkspaceError(f"作業範囲の外は触れない: {relative}") from exc
    return candidate


def _run_split(args: list[str], timeout: float = 120.0) -> tuple[int, str, str]:
    """workspace 内でコマンドを実行し、(終了コード, 標準出力, 標準エラー) を返す。

    **機械が読む出力にはこちらを使う。** `_run` は 2 つを連結するので、
    警告が 1 行混ざるだけで結果が壊れる。実測(2026-09-06):

        git diff --name-only
        -> sandbox/calc.py
        -> warning: in the working copy of 'sandbox/calc.py',
             LF will be replaced by CRLF the next time Git touches it

    この警告行が**ファイル名として**扱われ、音声でそのまま読み上げられた。
    """
    proc = subprocess.run(
        args,
        cwd=_workspace,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    return proc.returncode, (proc.stdout or ""), (proc.stderr or "")


def _run(args: list[str], timeout: float = 120.0) -> tuple[int, str]:
    """workspace 内でコマンドを実行し、(終了コード, 出力) を返す。

    人に見せる文面向け。標準エラーも混ぜる(pytest の失敗理由が
    そちらに出るため)。**一覧を機械で読むなら `_run_split` を使うこと。**
    """
    code, out, err = _run_split(args, timeout)
    return code, out + err


# --------------------------------------------------------------------------
# 読み取り専用
# --------------------------------------------------------------------------

def dev_status() -> str:
    """作業ツリーの状態を一文にまとめる。

    件数の数え方に注意が要る。以前は `M` で始まる行だけを「変更」と数えていて、
    リネーム(`R`)・削除(`D`)・追加(`A`)が件数から抜けていた。

        生の git:  MM keep.py / R old.py -> renamed.py / ?? new.txt
        道具:      「変更1件、未追跡1件」  ← リネームが消えている

    名前は正しく並ぶので気づきにくく、**数字だけが嘘をつく**。
    これを読んだモデルは「変更は1つだけ」と判断する。
    未追跡(`??`)以外はすべて変更として数える。
    """
    code, out = _run(["git", "status", "--porcelain", "-b"])
    if code != 0:
        return "gitリポジトリの状態を取得できなかった"

    lines = [line for line in out.splitlines() if line.strip()]
    branch = "不明"
    fresh = False
    if lines and lines[0].startswith("##"):
        head = lines[0][2:].strip()
        # まだコミットが無い repo では `## No commits yet on <branch>` が出る。
        # そのまま切ると「ブランチNo commits yet on master」になる。
        if head.lower().startswith("no commits yet on "):
            branch = head[len("No commits yet on "):].strip()
            fresh = True
        else:
            branch = head.split("...")[0].strip()
        lines = lines[1:]

    prefix = f"ブランチ{branch}"
    if fresh:
        prefix += "(まだコミットがありません)"

    if not lines:
        return f"{prefix}、変更なし。作業ツリーはきれいです"

    untracked = [line for line in lines if line.startswith("??")]
    changed = [line for line in lines if not line.startswith("??")]

    parts = [prefix]
    if changed:
        parts.append(f"変更{len(changed)}件")
    if untracked:
        parts.append(f"未追跡{len(untracked)}件")
    names = [line[3:].strip() for line in lines[:3]]
    return "、".join(parts) + "。" + "、".join(names) + ("など" if len(lines) > 3 else "")


def dev_recent_commits(count: int = 3) -> str:
    """直近のコミットを読み上げ用に短くまとめる。"""
    n = max(1, min(int(count or 3), 10))
    code, out = _run(["git", "log", f"-{n}", "--pretty=format:%s"])
    if code != 0:
        # **失敗と「まだ無い」を区別する。** 検索で一度これを混同し、
        # 失敗の文言だけを見たモデルが自分の記憶から答えた
        # (docs/knowledge-and-search.md)。同じ型をここでも避ける。
        head_code, _ = _run(["git", "rev-parse", "--verify", "HEAD"])
        if head_code != 0:
            return "まだコミットがありません"
        return "コミット履歴を取得できなかった"
    subjects = [s.strip() for s in out.splitlines() if s.strip()]
    if not subjects:
        return "コミットがまだありません"
    # 件名は長いので先頭だけ読み上げる。全文が要るなら画面を見てもらう。
    shortened = [s if len(s) <= 40 else s[:40] + "…" for s in subjects]
    return f"直近{len(shortened)}件。" + "。".join(shortened)


def dev_run_tests(target: str | None = None) -> str:
    """テストを実行し、結果を一文で返す。"""
    return run_tests_detail(target)[1]


def run_tests_detail(target: str | None = None) -> tuple[bool, str]:
    """テストを実行し、(通ったか, 読み上げ用の一文) を返す。

    失敗したテストの識別子まで要るなら `run_tests_report` を使う。

    真偽値を分けて返すのは、呼び出し側が**日本語の要約を文字列照合して**
    成否を判定するのを避けるため。実測で、コードエージェントは
    「5件中3件が失敗」を受け取った直後に完了を宣言していた。
    完了判定を機械可読な信号に載せ替える必要がある。

    出力が長大なので、件数と失敗したテスト名だけに畳む。
    """
    # -q は pyproject.toml の addopts に既に入っている。ここで重ねると -qq になり、
    # 「33 passed」の集計行ごと抑制されて結果を読み取れなくなる(実測)。
    # **-B**: bytecode を書かない。作業中にファイルを書き換えるので、
    # 同じ秒に同じサイズで書き戻すと古い .pyc が使われる
    # (2026-09-08 に 12 課題の judge 側で実際に踏んだ)。
    args = [sys.executable, "-B", "-m", "pytest", "--no-header", "-p", "no:cacheprovider"]

    # **対象を省略されても必ずパスを渡す。**
    # 渡さないと pyproject.toml の `testpaths = ["eval"]` が効いて eval/ だけが走る。
    # 実測でこれが実害を出した: sandbox が壊れている状態で
    #   dev_run_tests()  → 「401件すべて成功しました」(eval/ しか走っていない)
    #   dev_run_tests(".") → 「470件中3件が失敗」
    # 前者を見たモデルは「テストは通っています。計算式は合っています」と結論して
    # 作業をやめた。**道具が嘘をつくと、その先の判断は全部無駄になる。**
    args.append(_safe_path(target or ".").as_posix())
    try:
        code, out = _run(args, timeout=900.0)
    except subprocess.TimeoutExpired:
        return False, "テストが15分を超えたため打ち切った"

    counts: dict[str, int] = {}
    for key in ("passed", "failed", "error", "skipped"):
        match = re.search(rf"(\d+) {key}", out)
        if match:
            counts[key] = int(match.group(1))

    failed_names = re.findall(r"^FAILED (\S+)", out, re.MULTILINE)
    # `run_tests_report` から取り出すための控え。**戻り値の形は変えない。**
    # run_tests_detail は 5 箇所から呼ばれており、tuple を伸ばすと全部が壊れる。
    global _last_failed_nodeids
    _last_failed_nodeids = list(failed_names)
    total = sum(counts.values())
    if not total:
        # 集計行が読めなくても、終了コードだけは信用できる。黙るより良い。
        return (code == 0), (
            "テストは通りました" if code == 0
            else f"テストが失敗しました(終了コード{code})"
        )

    if code == 0:
        return True, f"{total}件すべて成功しました"

    detail = f"{total}件中{counts.get('failed', 0) + counts.get('error', 0)}件が失敗"
    if failed_names:
        # **nodeid をそのまま渡す。** 以前は `split("::")[-1]` でテスト名だけに
        # していたが、**どのファイルかを握りつぶしていた。**
        # 2026-09-09 の T7(「sandbox のテストが1件失敗している」)で、
        # 素も含めた全モデルがここで詰まっていた。range を絞って流すところまでは
        # 正しく辿り着き、「最初の失敗は test_api」を受け取ったあと、
        # ファイルを探すために find_in_repo を打って迷子になる。
        # nodeid には `sandbox/test_router.py::test_api` と書いてある。
        detail += f"。最初の失敗は{failed_names[0]}"
        if len(failed_names) > 1:
            detail += f"、ほか{len(failed_names) - 1}件"

    # assertion の中身を返すのは実測に基づく。以前は名前しか返さず、
    # コードエージェントは自分の誤りに気づく信号を持てなかった。
    # 「前方一致の優先順位」のようなバグで、同じ誤修正を繰り返して打ち切られた。
    asserts = [
        line.strip()
        for line in out.splitlines()
        if line.strip().startswith("E ") and "assert" in line
    ]
    if asserts:
        detail += "。" + asserts[0][:_MAX_ASSERT_CHARS]
    return False, detail


def run_tests_report(target: str | None = None) -> tuple[bool, str, list[str]]:
    """テストを実行し、(通ったか, 一文, 失敗したテストの識別子) を返す。

    識別子は pytest の nodeid(`sandbox/test_router.py::test_api`)。
    **どのファイルが疑わしいかは、ここに既に書いてある。**

    2026-09-07 の実測で、この 4B が落とすのは書く力ではなく
    「どこが壊れているか自分で絞る」力だと分かった。同じバグ・同じファイルでも、

        「sandbox/router.py と routes_table.py を調べて」 -> 通る
        「sandbox のテストが1件失敗している」            -> 落ちる

    絞り込みは pytest ができる。**モデルにやらせる必要のない仕事**なので、
    構造化して取り出せるようにする。
    """
    global _last_failed_nodeids
    _last_failed_nodeids = []
    passed, detail = run_tests_detail(target)
    return passed, detail, list(_last_failed_nodeids)


def dev_read_file(path: str, start_line: int = 1, line_count: int = 40) -> str:
    """ファイルの一部を読む。読み上げ向けに行数を絞る。"""
    try:
        target = _safe_path(path)
    except WorkspaceError as exc:
        return str(exc)
    if not target.is_file():
        return f"{path}というファイルは見つからなかった"

    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, int(start_line or 1))
    count = max(1, min(int(line_count or 40), 200))
    chunk = lines[start - 1 : start - 1 + count]
    if not chunk:
        return f"{path}の{start}行目以降には内容がない。全{len(lines)}行"
    body = "\n".join(f"{start + i}: {line}" for i, line in enumerate(chunk))
    return f"{path} の {start}行目から{len(chunk)}行(全{len(lines)}行)\n{body}"


def dev_find(pattern: str, path: str = ".", regex: bool = False) -> str:
    r"""リポジトリ内を検索し、見つかった場所を列挙する。

    既定を固定文字列検索(`-F`)にしているのは実測に基づく。
    以前は既定で正規表現として渡していたため、`stamp\(` のような
    ごく普通の検索語が `fatal: Unmatched ( or \(` で失敗し、
    しかも理由を伝えず「検索に失敗した」とだけ返していた。
    コードエージェントはそれを見て**同じ検索を15回繰り返して打ち切られた**。

    課題セットの複製(`_tasks/broken`, `_tasks/fixed`)を検索から外している。
    同じ定義が壊した版・直した版で 3 回出るため、外さないとヒットの
    大半が複製になる(実測: `def format` は 3 件中 3 件が複製だった)。

    件数だけでなく場所を列挙するのも実測に基づく。
    以前は「57件、36ファイルで見つかった。最初は…」としか返さず、
    呼び出し箇所を洗う手段が存在しなかった。
    """
    try:
        root = _safe_path(path)
    except WorkspaceError as exc:
        return str(exc)

    args = ["git", "grep", "-n", "-I"]
    if not regex:
        args.append("-F")  # 固定文字列。メタ文字を含む検索語で落ちない
    args += ["--", pattern, root.as_posix(), *_FIND_EXCLUDES]

    code, out = _run(args)
    if code not in (0, 1):
        detail = out.strip().splitlines()[-1] if out.strip() else ""
        hint = "。正規表現として解釈させたい場合は regex を指定する" if not regex else "。固定文字列として解釈させたい場合は regex を False にしてください"
        return f"検索に失敗した: {detail[:120]}{hint}"

    hits = [line for line in out.splitlines() if line.strip()]
    if not hits:
        return f"{pattern}は見つからなかった"

    # 読み上げ用に件数を先に言い、場所は編集に使えるだけ列挙する。
    shown = hits[:_MAX_FIND_HITS]
    places = []
    for hit in shown:
        parts = hit.split(":", 2)
        if len(parts) >= 2:
            places.append(f"{parts[0]}:{parts[1]}")
    files = sorted({h.split(":")[0] for h in hits})
    head = f"{len(hits)}件、{len(files)}ファイル。"
    body = " / ".join(places)
    if len(hits) > len(shown):
        body += f" ほか{len(hits) - len(shown)}件"
    return head + body


def dev_list_changes() -> str:
    """未コミットの変更内容を要約する。"""
    code, out = _run(["git", "diff", "--stat"])
    if code != 0:
        return "差分を取得できなかった"
    lines = [line for line in out.splitlines() if line.strip()]
    if not lines:
        return "未コミットの変更はありません"
    summary = lines[-1].strip()
    files = [line.split("|")[0].strip() for line in lines[:-1][:3]]
    return f"{summary}。{'、'.join(files)}" + ("など" if len(lines) - 1 > 3 else "")


# --------------------------------------------------------------------------
# 書き込み(既定では無効。呼び出し側が明示的に有効化する)
# --------------------------------------------------------------------------

#: チェックポイントの置き場所。`refs/heads/` の外なので、ブランチにも
#: `git log` にも出てこない。**履歴に混ざらないことが要件。**
CHECKPOINT_REF: Final[str] = "refs/jarvis/checkpoint"


def dev_checkpoint(message: str = "作業前のチェックポイント") -> str:
    """いまの状態を控えて、いつでも戻れるようにする。**履歴は汚さない。**

    書き込み系の道具を使う前に必ず呼ぶ。

    以前はここで `git add -A` してコミットしていた。これは
    **エージェントと無関係な、書きかけの変更まで巻き込む。**
    2026-09-05 に実際に踏んだ: driver.py を編集している最中に
    コード作業を走らせたところ、その編集が
    「コード作業の前: sandbox/geom.py の面積の計算が…」という
    **身に覚えのないコミットの中に入った。** 消えてはいないが、
    自分が書いた変更が他人の名前で履歴に残るのは事故である。

    いまは `git stash create` で作業ツリーを指すコミットだけを作り、
    `refs/jarvis/checkpoint` に置く。**HEAD も作業ツリーも branch も動かさない。**

    Note:
        `git stash create` は**追跡されていないファイルを含まない**。
        新規ファイルは控えの対象外になる。
    """
    code, out = _run(["git", "stash", "create", str(message)[:200]])
    if code != 0:
        return "チェックポイントを作れなかった"
    sha = out.strip().splitlines()[-1].strip() if out.strip() else ""
    if not sha:
        return "変更がないのでチェックポイントは作らなかった"
    code, _ = _run(["git", "update-ref", CHECKPOINT_REF, sha])
    if code != 0:
        return "チェックポイントを作れなかった"
    return f"チェックポイントを作りました。git checkout {CHECKPOINT_REF} -- . で戻せます"


def refusal(command: str) -> str | None:
    """**実行してよいかだけを決める。何も動かさない。**

    `dev_run_command` から切り出した。**切り出した理由が大事。**
    以前は判定と実行が同じ関数の中にあり、試験は
    `dev_run_command("git clean -fdx")` を**実際に呼んで**断られることを
    確かめていた。つまり

      **ガードが壊れた瞬間に、それを検知するはずの試験が破壊を実行する。**

    2026-10-30、git の許可リストに変異試験をかけようとして実際に踏んだ
    (`git  reset  --hard` と `rm -rf .` が走る寸前だった)。
    安全装置の試験が「コードが正しいときだけ安全」なのは逆立ちしている。

    断る理由(文字列)を返し、通してよければ `None` を返す。
    """
    text = str(command or "").strip()
    if not text:
        return "コマンドが空でした"

    lowered = text.lower()
    for blocked in _BLOCKED_PATTERNS:
        if blocked in lowered:
            return f"この操作は安全のため実行しません({blocked.strip()}を含むため)"

    parts = text.split()
    head = pathlib.Path(parts[0]).stem.lower()
    if head not in _ALLOWED_COMMANDS:
        allowed = "、".join(sorted(_ALLOWED_COMMANDS))
        return f"{parts[0]}は許可されていません。使えるのは{allowed}です"

    # `git` も `python` と同じく**サブコマンドまで見る**。
    # **判定は分割後の argv で行う** — 生の文字列への部分一致は空白の数で
    # すり抜ける(`git  reset  --hard`)。
    if head == "git":
        # `-c` と `-C` は**サブコマンドより前に効く**。`-c alias.x=!sh` で
        # 任意のシェルが動き、`-C <dir>` で別のリポジトリを触れる。
        for token in parts[1:]:
            if token in ("-c", "-C") or token.startswith(("-c", "-C")):
                return ("git の -c と -C は使えません"
                        "(エイリアス経由で任意のコマンドが動くため)")
            if not token.startswith("-"):
                break
        words = [t for t in parts[1:] if not t.startswith("-")]
        if not words:
            return "git はサブコマンドが要ります"
        if words[0].lower() not in _ALLOWED_GIT:
            allowed = "、".join(sorted(_ALLOWED_GIT))
            return (f"git {words[0]} は許可されていません。"
                    f"使えるのは{allowed}だけです")

    # `python` は許可リストにあるが、**そのままでは何でも実行できる**。
    # サブコマンドまで見て、名指ししたモジュールだけを通す。
    if head == "python":
        if len(parts) >= 2 and parts[1] == "-m" and len(parts) >= 3:
            module = parts[2].split(".")[0]
            if module not in _ALLOWED_PYTHON_MODULES:
                return (
                    f"python -m {module} は許可されていません。"
                    f"使えるのは{'、'.join(sorted(_ALLOWED_PYTHON_MODULES))}だけです"
                )
        else:
            # -c(インラインコード)、-(標準入力)、スクリプト直接実行は用途が無い。
            return (
                "python は -m でモジュールを指定する形だけ使えます"
                f"({'、'.join(sorted(_ALLOWED_PYTHON_MODULES))})"
            )
    return None


def dev_run_command(command: str) -> str:
    """許可リストにあるコマンドだけ実行する。

    許可方式にしているのは、禁止リストには必ず抜けがあるため。
    **判定は `refusal` に分けてある** — 理由はそちらの docstring に。
    """
    text = str(command or "").strip()
    no = refusal(text)
    if no is not None:
        return no
    parts = text.split()
    head = pathlib.Path(parts[0]).stem.lower()

    # pytest / ruff / black は venv の PATH に無いことがあるので、
    # 必ず実行中の python 経由で呼ぶ。素の名前で叩くと環境依存で見つからない。
    if head in ("pytest", "ruff", "black"):
        parts = [sys.executable, "-m", head, *parts[1:]]
    elif head == "python":
        # `python -m pytest` も同じ扱いにする。PATH の python は venv の外を
        # 指すことがあり、そのままだと「pytest が無い」で落ちる(実測)。
        parts = [sys.executable, *parts[1:]]

    try:
        code, out = _run(parts, timeout=600.0)
    except subprocess.TimeoutExpired:
        return "コマンドが10分を超えたため打ち切った"
    except FileNotFoundError:
        return f"{parts[0]}が見つからなかった"

    tail = [line for line in out.splitlines() if line.strip()][-3:]
    status = "成功" if code == 0 else f"終了コード{code}"
    return f"{status}。" + "。".join(line[:80] for line in tail) if tail else status


# --------------------------------------------------------------------------
# スキーマ
# --------------------------------------------------------------------------

def _fn(name: str, description: str, properties: dict | None = None,
        required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        },
    }




def dev_code_task(instruction: str) -> str:
    """コード編集をエージェントに任せる。

    `jarvis/codeagent.py` が読む・探す・置換する・テストするを自分で回し、
    **テストが通るまで完了を名乗れない**設計になっている。
    ここはその入口で、返すのは読み上げ用の一文だけ。

    遅い(実測 5〜26 秒、複雑なものは数分)ので `SLOW_TOOLS` に入れてある。
    先に「お調べします」の一言が出るので、無音で待たされずに済む。

    import を関数の中でしているのは循環を避けるため。
    `codeagent` はこの module を import している。

    Args:
        instruction: 何をしてほしいか。対象のファイル名を含めると精度が上がる。

    Returns:
        結果を述べた短い文字列。失敗も正直に返す。
    """
    from jarvis import codeagent

    text = str(instruction or "").strip()
    if not text:
        return "何をしてほしいのか分からなかった"

    result = codeagent.run_code_task(text)
    if result.ok:
        changed = "、".join(result.files_changed[:3]) or "変更なし"
        return f"{result.voice_summary} 触ったのは{changed}"
    return f"できませんでした。{result.voice_summary}"


READ_ONLY_DEV_TOOLS: Final[list[dict[str, Any]]] = [
    _fn(
        "dev_status",
        "開発中のリポジトリの状態を確認する。「いまどうなってる」「変更ある?」"
        "のように作業の状況を尋ねられたときに呼ぶ。雑談では呼ばない。",
    ),
    _fn(
        "dev_recent_commits",
        "直近のコミットを確認する。「何をコミットした」「最近の作業は」"
        "のように履歴を尋ねられたときに呼ぶ。",
        {"count": {"type": "integer", "description": "何件見るか。省略時は3件。"}},
    ),
    _fn(
        "dev_run_tests",
        "テストを実行して結果を確認する。「テスト通った」「テスト流して」"
        "のように依頼されたときに呼ぶ。実行には時間がかかる。",
        {"target": {"type": "string", "description": "対象のファイルやディレクトリ。省略時は全部。"}},
    ),
    _fn(
        "dev_list_changes",
        "まだコミットしていない変更の内容を確認する。"
        "「何を変えた」「差分は」と尋ねられたときに呼ぶ。",
    ),
    _fn(
        "dev_read_file",
        "ファイルの中身を読む。「あのファイルの中身」「何行目に何がある」"
        "のように内容を尋ねられたときに呼ぶ。",
        {
            "path": {"type": "string", "description": "リポジトリからの相対パス。"},
            "start_line": {"type": "integer", "description": "読み始める行。省略時は1行目。"},
            "line_count": {"type": "integer", "description": "読む行数。省略時は40行。"},
        },
        ["path"],
    ),
    _fn(
        "dev_find",
        "リポジトリ内から文字列を検索する。「どこに書いてある」「使っている場所」"
        "のように場所を尋ねられたときに呼ぶ。",
        {
            "pattern": {"type": "string", "description": "探す文字列。"},
            "path": {"type": "string", "description": "探す範囲。省略時は全体。"},
        },
        ["pattern"],
    ),
]

def dev_repair(target: str = ".") -> str:
    """落ちているテストを、場所を名指しして直させる。

    **`dev_code_task` との違いは、こちらが場所を自分で割り出すこと。**

    2026-09-07 の実測で、この 4B が落とすのは書く力ではなく
    「どこが壊れているか自分で絞る力」だった。同じバグ・同じファイルでも、

        「router.py と routes_table.py を調べて」 -> 通る
        「テストが1件失敗している」              -> 落ちる

    絞り込みは pytest の出力から機械的にできる。`jarvis/mechanic.py` が
    それをやって、通る形の指示に組み替えてから `codeagent` に渡す。

    直らなければ**元に戻す**ので、半端に書き換わった状態は残らない。

    Args:
        target: pytest に渡す範囲。省略すると全体(**遅い**)。

    Returns:
        読み上げ用の一文。直っていないものを直したことにしない。
    """
    from jarvis import mechanic

    try:
        attempts = mechanic.repair(target=str(target or "."))
    except Exception as exc:  # noqa: BLE001
        return f"修理を試みましたが失敗しました({type(exc).__name__})"
    return mechanic.summarize(attempts)


WRITE_DEV_TOOLS: Final[list[dict[str, Any]]] = [
    _fn(
        "dev_code_task",
        "コードの修正・追加をエージェントに任せる。「〜を直して」「〜を追加して」"
        "のように**実際にファイルを書き換えてほしい**と頼まれたときに呼ぶ。"
        "状態を見るだけ・読むだけの依頼では呼ばない。",
        {"instruction": {
            "type": "string",
            "description": (
                "何をしてほしいかを1文で。対象のファイル名を含めること。"
                "ユーザーの言葉をそのまま渡してよい。"
            ),
        }},
        required=["instruction"],
    ),
    _fn(
        "dev_repair",
        "落ちているテストを直す。「テスト直しておいて」「赤いところを直して」"
        "のように**どこが壊れているかを言われていない**ときに呼ぶ。"
        "直す場所を自分で突き止めるので、ファイル名は要らない。"
        "直らなければ元に戻すので、半端な状態は残らない。",
        {"target": {
            "type": "string",
            "description": "調べる範囲。分かっていれば渡す。省略すると全体で遅い。",
        }},
    ),
    _fn(
        "dev_checkpoint",
        "いまの状態をコミットして、あとで戻れるようにする。"
        "ファイルを変更する前や、区切りのついたときに呼ぶ。",
        {"message": {"type": "string", "description": "何をした時点かを表す短い説明。"}},
    ),
    _fn(
        "dev_run_command",
        "開発用のコマンドを実行する。実行できるのは pytest、ruff、black、python、git だけ。"
        "ファイルの削除、git push、reset は実行できない。",
        {"command": {"type": "string", "description": "実行するコマンド全体。"}},
        ["command"],
    ),
]

DEV_TOOL_IMPLS: Final[dict[str, Callable[..., str]]] = {
    "dev_status": dev_status,
    "dev_recent_commits": dev_recent_commits,
    "dev_run_tests": dev_run_tests,
    "dev_list_changes": dev_list_changes,
    "dev_read_file": dev_read_file,
    "dev_find": dev_find,
    "dev_code_task": dev_code_task,
    "dev_repair": dev_repair,
    "dev_checkpoint": dev_checkpoint,
    "dev_run_command": dev_run_command,
}

#: 既定では読み取りだけを公開する。書き込みは呼び出し側が明示的に足す。
DEV_TOOLS: Final[list[dict[str, Any]]] = READ_ONLY_DEV_TOOLS


def register(include_write: bool = False) -> list[str]:
    """開発用の実装を jarvis.tools 側の呼び出し表に載せ、権限分類にも反映する。

    `chat_with_tools` は `jarvis.tools.call_tool` を通してツールを実行するので、
    スキーマを渡すだけでは `unknown tool` になる。実装も登録する必要がある。

    読み取りと書き込みを分けているのは、書き込み系がファイルとシェルに触るため。
    音声の誤認識が事故になりうるので、既定では載せない。

    **権限分類にも必ず載せる。**
    `jarvis/tools.py` は import 時に
    `assert READ_ONLY_TOOLS | WRITE_TOOLS == set(TOOL_IMPLS)` で漏れを止めているが、
    ここは**その assert が走ったあと**なので検査をすり抜ける。
    実際、以前ここには分類を更新しようとするコードがありながら
    `isinstance(frozenset, set)` が常に偽で**黙って何もしていなかった**。
    その結果 `dev_run_command` / `dev_code_task` / `dev_checkpoint` という
    一番危ない道具が分類から漏れていた。

    分類は「将来、書き込み系だけ確認を挟む」ための土台である。
    土台に穴があると、その上に建てた確認は危ないものを素通りさせる。

    Args:
        include_write: 書き込み系も登録するか。

    Returns:
        登録した関数名のリスト。
    """
    from jarvis import tools as base_tools

    read_only = [t["function"]["name"] for t in READ_ONLY_DEV_TOOLS]
    write = [t["function"]["name"] for t in WRITE_DEV_TOOLS] if include_write else []

    for name in read_only + write:
        base_tools.TOOL_IMPLS[name] = DEV_TOOL_IMPLS[name]

    base_tools.READ_ONLY_TOOLS = base_tools.READ_ONLY_TOOLS | frozenset(read_only)
    base_tools.WRITE_TOOLS = base_tools.WRITE_TOOLS | frozenset(write)

    # 登録し終えた状態でも不変条件が成り立つことを確かめる。
    # import 時の assert と同じものを、ここでもう一度見る。
    classified = base_tools.READ_ONLY_TOOLS | base_tools.WRITE_TOOLS
    missing = set(base_tools.TOOL_IMPLS) - classified
    assert not missing, f"権限分類が漏れている道具: {sorted(missing)}"
    overlap = base_tools.READ_ONLY_TOOLS & base_tools.WRITE_TOOLS
    assert not overlap, f"読み書き両方に分類されている: {sorted(overlap)}"

    return read_only + write
