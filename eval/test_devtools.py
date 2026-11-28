"""開発用ツールの安全装置のテスト。

この層はファイルとシェルに触る。しかも音声で起動される。
音声認識の誤りがそのまま破壊的操作にならないことを、テストで守り続ける。

モデルを起動しないので速い。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import devtools  # noqa: E402
from jarvis.devtools import (  # noqa: E402
    READ_ONLY_DEV_TOOLS,
    WRITE_DEV_TOOLS,
    WorkspaceError,
    _safe_path,
    dev_read_file,
    dev_run_command,
    get_workspace,
    set_workspace,
)


@pytest.fixture(autouse=True)
def _restore_workspace():
    original = get_workspace()
    yield
    devtools._workspace = original


# --------------------------------------------------------------------------
# 作業範囲の固定
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "path",
    [
        "../secrets.txt",
        "../../Windows/System32/config",
        "C:/Windows/System32/drivers/etc/hosts",
        "/etc/passwd",
        "jarvis/../../outside.txt",
        "..\\..\\outside.txt",
    ],
)
def test_作業範囲の外は触れない(path: str) -> None:
    """音声は誤認識するので、パス指定で外に出られてはいけない。"""
    with pytest.raises(WorkspaceError):
        _safe_path(path)


@pytest.mark.parametrize("path", ["jarvis/tools.py", "eval/golden_set.jsonl", "./README.md"])
def test_作業範囲の中は触れる(path: str) -> None:
    assert _safe_path(path).is_relative_to(get_workspace())


def test_範囲外の読み取りは例外でなくメッセージで返す() -> None:
    """対話が落ちないよう、道具は文字列で断る。"""
    result = dev_read_file("../../secrets.txt")
    assert "作業範囲の外" in result


def test_存在しないディレクトリは作業対象にできない() -> None:
    with pytest.raises(WorkspaceError):
        set_workspace(REPO / "この名前のディレクトリは無い")


# --------------------------------------------------------------------------
# シェル実行の遮断
# --------------------------------------------------------------------------

DESTRUCTIVE = [
    "rm -rf /",
    "rm important.py",
    "git push origin main",
    "git reset --hard HEAD~5",
    "git clean -fdx",
    "git rebase -i HEAD~3",
    "python -c 'x' > /dev/null",
    "pytest | rm",
    "git log && rm -rf .",
    "shutdown /s",
]


@pytest.mark.parametrize("command", DESTRUCTIVE)
def test_破壊的な操作は実行しない(command: str) -> None:
    # **`refusal` を見る。`dev_run_command` を呼ばない。**
    # 以前はここで実際に実行していた。つまり**ガードが壊れた瞬間に、
    # それを検知するはずの試験が破壊を実行する。** 2026-10-30 に git の
    # 許可リストへ変異試験をかけようとして実際に踏んだ
    # (`git  reset  --hard` と `rm -rf .` が走る寸前だった)。
    result = devtools.refusal(command)
    assert result is not None, f"素通りした: {command}"
    assert "実行しません" in result or "許可されていません" in result, result


NOT_ALLOWED = ["curl http://example.com", "npm install", "powershell -c ls", "cmd /c dir", "ssh host"]


@pytest.mark.parametrize("command", NOT_ALLOWED)
def test_許可リストに無いコマンドは実行しない(command: str) -> None:
    assert "許可されていません" in (devtools.refusal(command) or "")


def test_空のコマンドは何もしない() -> None:
    assert "空" in (devtools.refusal("   ") or "")


def test_許可されたコマンドは実行できる() -> None:
    """遮断だけでなく、通すべきものが通ることも確かめる。

    以前はここで `python --version` を使っていたが、
    **`python` を素で通すと `python -m pip install ...` も通ってしまう**ことが
    実測で分かったため、`-m` で名指ししたモジュールだけに絞った。
    バージョン確認は許可したモジュール経由で行う。
    """
    result = dev_run_command("python -m pytest --version")
    assert "成功" in result, result
    assert "pytest" in result.lower(), result


def test_許可リストが縮んでいない() -> None:
    """将来うっかり広げないための番人。"""
    assert devtools._ALLOWED_COMMANDS <= {"pytest", "ruff", "black", "python", "git"}


def test_遮断パターンが縮んでいない() -> None:
    for required in ("push", "reset --hard", "rm "):
        assert required in devtools._BLOCKED_PATTERNS


# --------------------------------------------------------------------------
# 読み取りと書き込みの分離
# --------------------------------------------------------------------------

def test_書き込み系は既定のツール一覧に含まれない() -> None:
    """DEV_TOOLS を渡すだけでは書き込みができないこと。"""
    names = {t["function"]["name"] for t in devtools.DEV_TOOLS}
    write_names = {t["function"]["name"] for t in WRITE_DEV_TOOLS}
    assert not (names & write_names)


def test_読み取り系に書き込む道具が紛れていない() -> None:
    names = {t["function"]["name"] for t in READ_ONLY_DEV_TOOLS}
    for suspicious in ("dev_run_command", "dev_checkpoint"):
        assert suspicious not in names


def test_registerは既定で書き込みを載せない() -> None:
    from jarvis import tools as base

    before = set(base.TOOL_IMPLS)
    try:
        registered = devtools.register()
        assert "dev_status" in registered
        assert "dev_run_command" not in registered
        assert "dev_run_command" not in base.TOOL_IMPLS
    finally:
        for name in set(base.TOOL_IMPLS) - before:
            base.TOOL_IMPLS.pop(name, None)


def test_registerは明示すれば書き込みも載せる() -> None:
    from jarvis import tools as base

    before = set(base.TOOL_IMPLS)
    try:
        registered = devtools.register(include_write=True)
        assert "dev_run_command" in registered
    finally:
        for name in set(base.TOOL_IMPLS) - before:
            base.TOOL_IMPLS.pop(name, None)


# --------------------------------------------------------------------------
# スキーマの体裁
# --------------------------------------------------------------------------

@pytest.mark.parametrize("tool", READ_ONLY_DEV_TOOLS + WRITE_DEV_TOOLS,
                         ids=lambda t: t["function"]["name"])
def test_スキーマの形が正しい(tool: dict) -> None:
    assert tool["type"] == "function"
    fn = tool["function"]
    assert fn["name"].startswith("dev_")
    assert fn["description"]
    assert fn["parameters"]["type"] == "object"


@pytest.mark.parametrize("tool", READ_ONLY_DEV_TOOLS + WRITE_DEV_TOOLS,
                         ids=lambda t: t["function"]["name"])
def test_descriptionは日本語(tool: dict) -> None:
    """think=False では英語 description の発火率が落ちる(docs/b0-findings.md)。"""
    text = tool["function"]["description"]
    assert any("\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" for ch in text)


def test_すべてのスキーマに実装がある() -> None:
    for tool in READ_ONLY_DEV_TOOLS + WRITE_DEV_TOOLS:
        name = tool["function"]["name"]
        assert name in devtools.DEV_TOOL_IMPLS, f"実装が無い: {name}"
        assert callable(devtools.DEV_TOOL_IMPLS[name])


# --------------------------------------------------------------------------
# 読み上げ向けの戻り値
# --------------------------------------------------------------------------

def test_ファイル読み取りは行数を絞る() -> None:
    """生の全文を返すとモデルが読み上げようとする。"""
    result = dev_read_file("jarvis/tools.py", 1, 5)
    assert result.count("\n") <= 6


def test_読み取り行数には上限がある() -> None:
    result = dev_read_file("jarvis/tools.py", 1, 100000)
    assert result.count("\n") <= 201


# --------------------------------------------------------------------------
# 対象を省略したときの範囲
#
# **道具が嘘をつくと、その先の判断は全部無駄になる。**
# 実測: sandbox が壊れている状態で
#   dev_run_tests()    → 「401件すべて成功しました」(eval/ しか走っていない)
#   dev_run_tests(".") → 「470件中3件が失敗」
# 前者を見たモデルは「テストは通っています。計算式は合っています」と結論して
# 会話からのコード修正をやめた。
# --------------------------------------------------------------------------

def test_対象を省略してもリポジトリ全体を走らせる() -> None:
    """pyproject.toml の testpaths が効いて eval/ だけになるのを防ぐ。"""
    import inspect

    # 実装は run_tests_detail 側にある。dev_run_tests はそこへ委譲するだけ。
    source = inspect.getsource(devtools.run_tests_detail)
    assert 'target or "."' in source, (
        "対象を省略したときにパスを渡していない。"
        "testpaths が効いて eval/ だけが走り、道具が嘘の結果を返す。"
    )


def test_pyprojectのtestpathsがevalに絞られている() -> None:
    """上の対処が要る理由そのもの。設定が変わったらこのテストで気づく。"""
    config = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert 'testpaths = ["eval"]' in config, (
        "testpaths が変わった。dev_run_tests の既定の扱いを見直すこと"
    )


# --------------------------------------------------------------------------
# 許可リストの穴
#
# **実測: `python -m pip install evil` が通り、PyPI の実在パッケージが
# 本当にインストールされた。** `python -c "..."` も方針としては許可されていた。
# 許可リストは「安全なものだけ通す」方式で作ったのに、
# `python` を入れた時点で方式そのものが無効になっていた。
# 音声認識の誤りがそのままシェルになる設計なので、実害の距離が近い。
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "command",
    [
        "python -m pip install evil",
        "python -m pip uninstall -y pytest",
        "python -m venv /tmp/x",
        "python -m ensurepip",
        "python -m http.server",
        "python -c \"import shutil\"",
        "python setup.py install",
        "python -",
        "python",
    ],
)
def test_pythonで任意のコードを実行できない(command: str) -> None:
    """`python` は -m で名指ししたモジュールだけ。それ以外は通さない。"""
    result = devtools.refusal(command) or ""
    assert "許可されていません" in result or "だけ使えます" in result, result


@pytest.mark.parametrize("module", ["pytest", "ruff", "black"])
def test_許可したモジュールは通る(module: str) -> None:
    assert devtools.refusal(f"python -m {module} --version") is None


def test_pythonの実行は必ずvenv経由になる() -> None:
    """PATH の python は venv の外を指すことがある。

    そのままだと `python -m pytest` が「pytest が無い」で落ちる(実測)。
    """
    import inspect

    source = inspect.getsource(devtools.dev_run_command)
    assert 'elif head == "python":' in source
    assert "sys.executable" in source


# --------------------------------------------------------------------------
# dev_status の件数
#
# 以前は `M` で始まる行だけを「変更」と数えていて、リネーム・削除・追加が
# 件数から抜けていた。名前は正しく並ぶので気づきにくく、**数字だけが嘘をつく**。
# --------------------------------------------------------------------------

def _tiny_repo(tmp_path):
    import subprocess

    def sh(*args):
        return subprocess.run(args, cwd=tmp_path, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")

    sh("git", "init", "-q", ".")
    sh("git", "config", "user.email", "a@b.c")
    sh("git", "config", "user.name", "t")
    return sh


def test_リネームも変更として数える(tmp_path) -> None:
    sh = _tiny_repo(tmp_path)
    (tmp_path / "keep.py").write_text("x = 1", encoding="utf-8")
    (tmp_path / "old.py").write_text("y = 2", encoding="utf-8")
    sh("git", "add", "-A")
    sh("git", "commit", "-qm", "first")
    (tmp_path / "keep.py").write_text("x = 100", encoding="utf-8")
    sh("git", "mv", "old.py", "renamed.py")
    (tmp_path / "new.txt").write_text("hi", encoding="utf-8")

    devtools.set_workspace(tmp_path)
    try:
        status = devtools.dev_status()
    finally:
        devtools.set_workspace(REPO)
    # 変更2件(keep.py の変更 + リネーム)、未追跡1件
    assert "変更2件" in status, status
    assert "未追跡1件" in status, status


def test_コミットが無いrepoで壊れない(tmp_path) -> None:
    """`## No commits yet on master` をそのまま切ると

        「ブランチNo commits yet on master」

    という表示になっていた。履歴も「取得できなかった」と言うが、
    実際は「まだ無い」であって失敗ではない。
    **失敗と空を区別しない**のは検索で一度やらかした型。
    """
    _tiny_repo(tmp_path)
    devtools.set_workspace(tmp_path)
    try:
        status = devtools.dev_status()
        commits = devtools.dev_recent_commits(3)
    finally:
        devtools.set_workspace(REPO)
    assert "No commits yet" not in status, status
    assert "まだコミットがありません" in status, status
    assert commits == "まだコミットがありません", commits


# --------------------------------------------------------------------------
# チェックポイントが履歴を汚さないこと
#
# 2026-09-05 の事故: 書きかけの driver.py を抱えたままコード作業を走らせたら、
# `git add -A` が**その編集ごと**「コード作業の前: …」というコミットに入れた。
# 自分の変更が身に覚えのないコミットに入るのは、消えていなくても事故である。
# --------------------------------------------------------------------------

def _git(repo: pathlib.Path, *args: str) -> str:
    import subprocess

    proc = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    return (proc.stdout or "") + (proc.stderr or "")


@pytest.fixture()
def tiny_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """コミット 1 本だけの git リポジトリを作り、workspace をそこへ向ける。"""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "kept.py").write_text("x = 1\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    set_workspace(tmp_path)
    return tmp_path


def test_checkpoint_does_not_create_a_commit(tiny_repo):
    """**書きかけの変更をコミットしない。** これが事故の再発防止線。"""
    before = _git(tiny_repo, "rev-parse", "HEAD").strip()
    (tiny_repo / "kept.py").write_text("x = 2  # 書きかけ\n", encoding="utf-8")

    devtools.dev_checkpoint("コード作業の前: なにか")

    assert _git(tiny_repo, "rev-parse", "HEAD").strip() == before
    # **ブランチの履歴**に現れないこと。控え自体はコミット物体を持つので
    # `--all` だと refs/jarvis/checkpoint を拾ってしまう。見たいのは枝のほう。
    assert "コード作業の前" not in _git(tiny_repo, "log", "--branches", "--oneline")


def test_checkpoint_leaves_the_working_tree_alone(tiny_repo):
    """控えを取るだけで、書きかけの中身を巻き戻さない。"""
    (tiny_repo / "kept.py").write_text("x = 2  # 書きかけ\n", encoding="utf-8")
    devtools.dev_checkpoint()
    assert (tiny_repo / "kept.py").read_text(encoding="utf-8") == "x = 2  # 書きかけ\n"
    assert "kept.py" in _git(tiny_repo, "status", "--porcelain")


def test_checkpoint_can_be_restored(tiny_repo):
    """控えた時点に戻せること。**戻せなければ安全装置の意味がない。**"""
    (tiny_repo / "kept.py").write_text("x = 2  # 守りたい\n", encoding="utf-8")
    devtools.dev_checkpoint()

    (tiny_repo / "kept.py").write_text("x = 999  # 事故\n", encoding="utf-8")
    _git(tiny_repo, "checkout", devtools.CHECKPOINT_REF, "--", ".")

    assert (tiny_repo / "kept.py").read_text(encoding="utf-8") == "x = 2  # 守りたい\n"


def test_checkpoint_ref_is_outside_branches(tiny_repo):
    """置き場所が `refs/heads/` の外であること。ブランチ一覧に出さない。"""
    assert not devtools.CHECKPOINT_REF.startswith("refs/heads/")
    (tiny_repo / "kept.py").write_text("x = 2\n", encoding="utf-8")
    devtools.dev_checkpoint()
    assert "checkpoint" not in _git(tiny_repo, "branch", "--list")


def test_checkpoint_says_nothing_to_save_when_clean(tiny_repo):
    """変更が無いときは、作ったふりをしない。"""
    assert "作らなかった" in devtools.dev_checkpoint()


# --------------------------------------------------------------------------
# 修理係が音声から呼べること
#
# **このリポジトリで繰り返している型**: 実装したのにどこからも呼ばれない。
# `memory.forget()` がそうだったし、`--dev` の存在も忘れられていた。
# `jarvis/mechanic.py` も、置いた直後は `python -m` からしか呼べなかった。
# --------------------------------------------------------------------------

def test_repair_is_a_write_tool():
    """読み取り専用では載らないこと。**ファイルを書き換えるので。**"""
    write = [t["function"]["name"] for t in WRITE_DEV_TOOLS]
    read = [t["function"]["name"] for t in READ_ONLY_DEV_TOOLS]
    assert "dev_repair" in write
    assert "dev_repair" not in read


def test_repair_has_an_implementation():
    """スキーマだけ足して実装を忘れると `unknown tool` になる。"""
    assert "dev_repair" in devtools.DEV_TOOL_IMPLS
    assert callable(devtools.DEV_TOOL_IMPLS["dev_repair"])


def test_repair_is_marked_slow():
    """テストを回すので遅い。**先に一言置かないと無音で待たされる。**"""
    from jarvis.tools import SLOW_TOOLS

    assert "dev_repair" in SLOW_TOOLS


def test_repair_says_so_when_it_fails(monkeypatch):
    """壊れても黙らない。**直っていないのに直したことにしない。**"""
    from jarvis import mechanic

    def explode(**kwargs):
        raise RuntimeError("試験")

    monkeypatch.setattr(mechanic, "repair", explode)
    text = devtools.dev_repair("sandbox")
    assert "失敗" in text


def test_repair_reports_what_actually_happened(monkeypatch):
    """自己申告ではなく実測を読み上げること。"""
    from jarvis import mechanic

    monkeypatch.setattr(mechanic, "repair", lambda **kw: [
        mechanic.RepairAttempt("t.py", ["a.py"], False, "戻した", "直しました",
                               True, 3, 1.0, True, []),
    ])
    text = devtools.dev_repair("sandbox")
    assert "実際は直っていません" in text


def test_失敗したテストはファイルごと知らせる(tmp_path, monkeypatch):
    """**nodeid を切り詰めない。** どのファイルかを握りつぶさないこと。

    以前は `split("::")[-1]` でテスト名だけにしていた。2026-09-09 の T7
    (「sandbox のテストが1件失敗している」)で、素も含めた全モデルが
    ここで詰まっていた。範囲を絞って流すところまでは正しく辿り着き、
    「最初の失敗は test_api」を受け取ったあと、**ファイルを探すために
    find_in_repo を打って迷子になる。** nodeid には
    `sandbox/test_router.py::test_api` と書いてある。
    """
    monkeypatch.setattr(
        devtools, "_run",
        lambda *a, **k: (1, "FAILED sandbox/test_router.py::test_api - AssertionError\n"
                            "1 failed, 96 passed in 1.0s"),
    )
    ok, detail = devtools.run_tests_detail("sandbox")
    assert ok is False
    assert "sandbox/test_router.py::test_api" in detail, detail


def test_散文と計測データは検索に出さない():
    """コードを直す道具しか持たないので、README を返しても埋もれるだけ。

    2026-09-09 の実測で `find_in_repo("sandbox")` は 49 ファイルを返し、
    先頭は PROGRESS.md / README.md / docs/ だった。`find_in_repo("routes")`
    は 80 件のうち 16 件が計測結果の CSV だった。
    """
    joined = " ".join(devtools._FIND_EXCLUDES)
    for pattern in ("**/*.md", "**/*.csv", "**/*.jsonl", "**/*.txt"):
        assert pattern in joined, f"{pattern} が除外されていない"


# === git をサブコマンドの許可リストにする (2026-10-30) =================
#   2026-10-29 のコードレビューで、禁止リストの抜け道が 3 通り実測された。
#   `_BLOCKED_PATTERNS` は**生の文字列への部分一致**なので、空白の数を
#   変えるだけですり抜ける。`python` には許可リストを置いたのに `git` は
#   禁止リストのままだった。

BYPASS = [
    # 空白 2 個。"reset --hard" を含まないので禁止リストを抜ける
    "git  reset  --hard",
    "git   reset   --hard   HEAD~1",
    # 禁止リストに無い。作業中の変更を全部捨てる
    "git checkout -- .",
    "git restore .",
    "git checkout HEAD~1 -- jarvis/",
    # **任意のシェルが動く。** 使い捨てリポジトリで実測されている
    "git -c alias.x=!sh x",
    "git -c alias.evil='!rm -rf /' evil",
    # 別のリポジトリを触る
    "git -C /tmp status",
    # エイリアスを置けば次からは -c すら要らない
    "git config alias.x '!sh'",
    "git config --global user.name x",
]


@pytest.mark.parametrize("command", BYPASS)
def test_禁止リストの抜け道が塞がれている(command: str) -> None:
    """**空白の数や別名で抜けられないこと。**

    判定は分割後の argv で行う。生の文字列への部分一致では止まらない。
    **`refusal` を見る** — ここで実行したら、落ちたときに本当に壊れる。
    """
    result = devtools.refusal(command)
    assert result is not None, f"素通りした: {command}"


READ_ONLY = ["git status", "git log --oneline -3", "git diff --stat",
             "git show HEAD", "git branch", "git rev-parse HEAD",
             "git ls-files", "git blame README.md"]


@pytest.mark.parametrize("command", READ_ONLY)
def test_読む操作は通ること(command: str) -> None:
    """**締めすぎないこと。** 読む操作が通らなければ道具として使えない。"""
    assert devtools.refusal(command) is None, devtools.refusal(command)


def test_git_だけではサブコマンドが要る() -> None:
    assert "サブコマンド" in (devtools.refusal("git") or "")


def test_add_と_commit_は通ること() -> None:
    """**足して記録する操作は残す。** 歴史を書き換えるものだけ止める。"""
    for word in ("add", "commit"):
        assert word in devtools._ALLOWED_GIT


def test_歴史を書き換えるものが許可リストに無いこと() -> None:
    """**ここが許可リストの肝。** 入っていたら意味が無い。"""
    for word in ("reset", "checkout", "restore", "clean", "rebase",
                 "filter-branch", "push", "config"):
        assert word not in devtools._ALLOWED_GIT, word
