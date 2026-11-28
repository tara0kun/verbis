"""コード編集を担うサブエージェント。

なぜ道具ではなくエージェントなのか
----------------------------------
コード編集は「ツールを 1 回呼ぶ」で終わらない。
読む → 理解する → 直す → 検証する、という多段のループが要る。
これを Jarvis 本体(4B・音声)にやらせると、
音声応答の軽さと編集能力のどちらも中途半端になる。

そこで役割を分ける。

    Jarvis (4B, 音声)  「ログの typo を直して」を理解し、仕事を丸ごと渡す
        ↓ dev_code_task(instruction)
    コード担当 (強いモデル)  自前のループで読み・書き・検証する
        ↓ 一文の報告
    Jarvis  「直しました。テストも通っています」と読み上げる

音声層は軽いまま、能力は必要な場所に置ける。

頭脳は差し替えられる
--------------------
`CodeBackend` を実装すれば頭脳を替えられる。既定はローカルの
コーダーモデルで、完全ローカル・無料・オフライン動作を保つ。
品質が足りない場合はクラウドの大きいモデルに差し替えられるが、
**月額と外部送信という取引**になることを承知の上で選ぶこと。

安全設計
--------
編集は元に戻せることが前提。開始前に必ず git チェックポイントを作り、
`devtools` の作業範囲固定と許可リストをそのまま継承する。
差分は必ず呼び出し側に返し、何をしたか分かるようにする。
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import re
import time
from collections.abc import Callable
from typing import Any, Final, Protocol

from jarvis import devtools

__all__ = [
    "CodeAgentResult",
    "CodeBackend",
    "LocalOllamaBackend",
    "get_backend",
    "run_code_task",
    "set_backend",
]

#: ループの上限。これを超えたら打ち切って、そこまでの結果を返す。
#:
#: 12 では確実に打ち切られていたので 20 にしていた。
#: 2026-09-08 に 12 課題を 6 本 x 3 種で測って周回数を数えたところ、
#: **20 を超えた回が 72 回中 7 回**あり、そのうち `jarvis-code-v3e4` の
#: T11 は 22 周で通していた。20 のままなら**通った回を落としていた。**
#: 24 に上げる。24 でもまだ 4 回打ち切られているので、これも十分ではない。
#:
#: 打ち切るとリポジトリが半端に壊れたまま残り、そこまでの時間も全部無駄になる。
#: **上限を惜しんで得をする場面が無い**ので、迷ったら大きいほうに寄せる。
#: `sandbox/_tasks/driver.py` の既定はここを見る。**物差しと製品を離さない。**
MAX_STEPS: Final[int] = 24
# 同一の呼び出しが何回続いたら警告を差し込むか。
_REPEAT_LIMIT: Final[int] = 3
#: 作業が終わっていないのに喋り出したとき、何回まで押し返すか。
#: 実測(T10)で、差し戻しの文面をそのまま読み上げて13手を残して終わった。
#: 無制限にすると押し問答になるので上限を置く。
_MAX_NUDGES: Final[int] = 2

#: 1 回の編集で書き換えてよい行数の上限。
#: 音声起点なので、意図しない大規模な書き換えを構造的に防ぐ。
MAX_EDIT_LINES: Final[int] = 400


@dataclasses.dataclass
class CodeAgentResult:
    """コード作業の結果。voice_summary だけが読み上げられる。"""

    ok: bool
    voice_summary: str
    steps: int
    files_changed: list[str]
    diff_stat: str
    transcript: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    #: 1 手ごとの (生成にかかった秒, 道具にかかった秒)。
    #: **総時間だけでは、遅いのが頭なのか手なのか分けられない。**
    timings: list[dict[str, float]] = dataclasses.field(default_factory=list)
    #: モデルに渡した messages そのもの。**学習データの採取に使う。**
    #:
    #: `transcript` は人が読むためのもので、結果を 200 字で切っている。
    #: 採取した軌跡を学習に回すには切れていない列が要るので、別に持つ。
    #: 既定は空。**採取のときだけ埋める**(結果 JSON を太らせないため)。
    messages: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    #: ループを回した回数。**`steps` とは単位が違う。**
    #:
    #: `steps` は transcript の長さで、1 回のループで道具を 2 つ呼べば 2 増える。
    #: そのため `steps` を上限と比べても、あとどれだけ余裕があったかは分からない。
    #: 上限に対する余裕を見たいときは必ずこちらを使う。
    turns: int = 0
    #: 手数の上限に当たって打ち切ったか。
    #:
    #: **これが立っている結果を、モデルの実力として並べてはいけない。**
    #: 測っているのは上限のほうである。2026-09-08 に 12 課題を上限 12 手で
    #: 測っていて、コード特化 4 件 / 家事版 2 件が打ち切られていた。
    #: 上限を 24 手にすると 0 件になり、差は 2 から 1 に縮んだ。
    #: `steps` は transcript の長さで上限とは単位が違うため、
    #: **手数を見ても打ち切りかどうかは分からない。**
    truncated: bool = False


class CodeBackend(Protocol):
    """コード担当の頭脳。差し替え可能にするための最小の口。"""

    name: str

    def complete(self, messages: list[dict[str, Any]], tools: list[dict]) -> dict[str, Any]:
        """messages と tools を渡し、生のレスポンス dict を返す。"""
        ...


class LocalOllamaBackend:
    """ローカルの Ollama モデルを頭脳にする。

    完全ローカル・無料・オフライン動作を保つ既定の選択。
    VRAM 8GB では対話用モデルと同時常駐できないので、
    Ollama が入れ替えることを前提にしている(数秒のロードが挟まる)。
    """

    def __init__(self, model: str = "qwen3.5:4b", num_predict: int = 800,
                 temperature: float = 0.0, seed: int | None = None,
                 top_k: int = 40) -> None:
        # 既定を qwen3.5:4b にしているのは実測に基づく。
        # コード特化の qwen2.5-coder:7b は、より大きいのにエージェント動作で壊れた
        # (role=tool を理解できず <tool_response> を echo する)。
        # qwen3.5:4b はネイティブの tool calling を持ち、ループが正しく回る。
        # コード能力よりエージェント能力のほうが、この用途では効く。
        self.name = model
        self.model = model
        self.num_predict = num_predict
        #: 温度。**計測は 0.0 のまま。** 0 より大きくするのは軌跡の採取だけ。
        #: 温度 0 では 1 課題から 1 本しか取れず、拒否サンプリングにならない。
        self.temperature = temperature
        #: 採取を再現できるようにする種。温度 0 なら意味を持たない。
        self.seed = seed
        #: 温度を上げたときに見る候補数。**1 のままだと温度が効かない。**
        self.top_k = top_k

    def complete(self, messages: list[dict[str, Any]], tools: list[dict]) -> dict[str, Any]:
        from jarvis import client as llm

        extra: dict[str, Any] = {}
        if self.seed is not None:
            extra["seed"] = self.seed
        if self.temperature > 0:
            # **`top_k` を開けないと温度も種も効かない。**
            # `client.DETERMINISTIC_OPTIONS` は top_k=1(上位1トークンのみ)で、
            # 計測を再現可能にするための既定である。ところがそのままだと
            # 温度を上げても出力は 1 つに定まる。
            #
            # 2026-09-09 に実測。温度 0.9 で種を 3 つ振っても 3 本とも
            # 文字まで同一だった。**拒否サンプリングの採取がすべて greedy
            # だった**ということで、86 回走らせてユニークな軌跡が 23 本
            # しか無かったのも、H17 が「0/18」だったのもこれで説明がつく
            # (実際には言い回し 2 種ぶんしか試していない)。
            #
            # 温度 0 のときは触らない。**計測の条件は変えない。**
            extra.setdefault("top_k", self.top_k)
        return llm.chat(
            self.model,
            messages,
            tools=tools,
            temperature=self.temperature,
            num_predict=self.num_predict,
            think=False,
            keep_alive="10m",
            **extra,
        )


_backend: CodeBackend = LocalOllamaBackend()


def get_backend() -> CodeBackend:
    return _backend


def set_backend(backend: CodeBackend) -> None:
    """頭脳を差し替える。クラウドに出す場合はここで明示する。"""
    global _backend
    _backend = backend


# --------------------------------------------------------------------------
# コード担当が使う道具
# --------------------------------------------------------------------------

def _read(path: str, start_line: int = 1, line_count: int = 120) -> str:
    return devtools.dev_read_file(path, start_line, line_count)


def _find(pattern: str, path: str = ".") -> str:
    return devtools.dev_find(pattern, path)


def _replace(path: str, old: str, new: str) -> str:
    """ファイル内の文字列を置換する。

    全文書き換えではなく置換にしているのは、
    モデルにファイル全体を書き直させると無関係な箇所まで変わるため。
    一致が 1 箇所に定まらない場合は拒否する。
    """
    try:
        target = devtools._safe_path(path)
    except devtools.WorkspaceError as exc:
        return f"失敗: {exc}"
    if not target.is_file():
        return f"失敗: {path} が無い"
    if not old:
        return "失敗: 置換前の文字列が空"

    text = target.read_text(encoding="utf-8")
    count = text.count(old)
    if count == 0:
        return f"失敗: 指定の文字列が {path} に見つからない"
    if count > 1:
        return f"失敗: {count} 箇所に一致するため確定できない。前後を含めて一意にすること"
    if abs(new.count("\n") - old.count("\n")) > MAX_EDIT_LINES:
        return f"失敗: 変更が {MAX_EDIT_LINES} 行を超える。分けて行うこと"

    # 改行を LF に固定する。既定の write_text は Windows で CRLF に変換し、
    # 1 箇所直しただけでファイル全体が差分になって何をしたか分からなくなる。
    target.write_text(text.replace(old, new, 1), encoding="utf-8", newline=chr(10))
    return f"成功: {path} を1箇所置換した"


def _write(path: str, content: str) -> str:
    """新しいファイルを作る、あるいは既存ファイルを丸ごと書き換える。

    このツールが無かったせいで、エージェントは新規ファイルを作れなかった。
    しかも実測では**作成を試みてすらいないのに「実装しました」と報告した**
    (docs/devtools.md)。ツールが無い作業を頼まれると、黙って落として
    成功を名乗るという最悪の壊れ方をする。
    """
    try:
        target = devtools._safe_path(path)
    except devtools.WorkspaceError as exc:
        return f"失敗: {exc}"
    if not str(content or "").strip():
        return "失敗: 中身が空"
    if content.count(chr(10)) > MAX_EDIT_LINES:
        return f"失敗: {MAX_EDIT_LINES} 行を超える。分けて行うこと"

    existed = target.is_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    # 改行を LF に固定する。既定の write_text は Windows で CRLF に変換し、
    # 1 行直しただけでもファイル全体が差分になる(実測で確認)。
    target.write_text(content, encoding="utf-8", newline=chr(10))
    return f"成功: {path} を{'書き換えた' if existed else '作成した'}"


def _tests(target: str | None = None) -> str:
    """テストを実行する。**かかった秒数を返り値に混ぜる。**

    対象を省略されたときにリポジトリ全体を指定するのは、
    pyproject.toml の `testpaths` が効いて一部しか走らないのを防ぐため。
    実測で、対象を省略すると eval/ だけが走り、
    編集したファイルのテストが実行されないまま「すべて成功」と出た。

    ただし全体は**高い**。2026-09-07 の実測(T7):

        jarvis-v18  target 省略     841 件  194 秒
        qwen3.5:4b  target=sandbox   69 件    0.4 秒

    同じ 3 件の失敗を見つけるのに 500 倍の時間を払っていた。
    値段が見えなければ選びようがないので、**結果に秒数を添える。**
    """
    started = time.perf_counter()
    text = devtools.dev_run_tests(target or ".")
    elapsed = time.perf_counter() - started
    if elapsed < 10:
        return text
    return (
        f"{text}{chr(10)}--- {elapsed:.0f} 秒かかりました"
        "(対象を指定していないためリポジトリ全体を実行しています)。"
        "調べたい範囲が分かっているなら target にファイルかディレクトリを渡してください。"
    )


def _done(summary: str) -> str:
    """作業の終了を宣言する。ループを抜けるための印。"""
    return f"完了: {summary}"


_AGENT_IMPLS: Final[dict[str, Callable[..., str]]] = {
    "read_file": _read,
    "find_in_repo": _find,
    "replace_in_file": _replace,
    "write_file": _write,
    "run_tests": _tests,
    "finish": _done,
}


def _tool(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


AGENT_TOOLS: Final[list[dict]] = [
    _tool(
        "read_file",
        "ファイルの中身を読む。編集する前に必ず読んで、現在の内容を確認すること。",
        {
            "path": {"type": "string", "description": "リポジトリからの相対パス"},
            "start_line": {"type": "integer", "description": "読み始める行"},
            "line_count": {"type": "integer", "description": "読む行数"},
        },
        ["path"],
    ),
    _tool(
        "find_in_repo",
        "リポジトリ内から文字列を検索し、どのファイルの何行目にあるかを調べる。"
        "**探す範囲が分かっているなら path で絞ること。**"
        "絞らないとリポジトリ全体が対象になり、無関係なファイルに埋もれる。",
        {
            "pattern": {"type": "string", "description": "探す文字列"},
            # **実装は最初から path を受け取れたのに、口に出していなかった。**
            # 2026-09-10 の実測で、T7(「sandbox のテストが1件失敗している」)を
            # 解こうとしたモデルが `find_in_repo("sandbox")` で 46 ファイルを
            # 受け取り、迷子になっていた。範囲を絞れれば済む話だった。
            "path": {
                "type": "string",
                "description": "探す範囲。ディレクトリかファイル。"
                               "省略するとリポジトリ全体(遅く、雑音が多い)",
            },
        },
        ["pattern"],
    ),
    _tool(
        "replace_in_file",
        "ファイル内の文字列を1箇所だけ置換する。"
        "old には周囲の行を含めて、ファイル内で一意に定まる文字列を渡すこと。"
        "複数箇所に一致すると失敗する。",
        {
            "path": {"type": "string", "description": "リポジトリからの相対パス"},
            "old": {"type": "string", "description": "置換前の文字列。一意に定まるまで前後を含める"},
            "new": {"type": "string", "description": "置換後の文字列"},
        },
        ["path", "old", "new"],
    ),
    _tool(
        "write_file",
        "新しいファイルを作る、または既存ファイルを丸ごと書き換える。"
        "既存ファイルの一部だけを直すときは replace_in_file を使うこと。"
        "新しいファイルが必要な作業では必ずこれを使う。"
        "使わずに「作成した」と報告してはいけない。",
        {
            "path": {"type": "string", "description": "リポジトリからの相対パス"},
            "content": {"type": "string", "description": "ファイルの中身全体"},
        },
        ["path", "content"],
    ),
    _tool(
        "run_tests",
        "テストを実行して、変更が壊していないか確かめる。編集したら必ず実行すること。",
        # **例に実在のパスを書かないこと。** 課題セットのファイル名を書けば
        # それは汚染であり、直したいのは道具の説明であって成績ではない。
        {"target": {"type": "string", "description": (
            "対象のファイルかディレクトリ。**必ず指定すること。**"
            "省略するとリポジトリ全体を実行するので、数百倍の時間がかかる。"
            "直したファイルか、それが入っているディレクトリを渡す"
        )}},
        [],
    ),
    _tool(
        "finish",
        "作業が終わったら呼ぶ。何をしたかを1文で要約して渡す。"
        "できなかった場合も、なぜできなかったかを1文で渡して終える。",
        {"summary": {"type": "string", "description": "何をしたかの1文"}},
        ["summary"],
    ),
]


_SYSTEM = """あなたはコード編集を担当するエージェントです。日本語で考え、日本語で報告します。

進め方:
1. まず read_file か find_in_repo で現状を確認する。読まずに編集しない
2. replace_in_file で最小限の変更を加える。無関係な箇所は触らない
3. run_tests で壊していないか確かめる
4. finish で1文の報告を返す

守ること:
- 指示された範囲だけを変える。ついでの改善はしない
- old には前後の行を含めて、ファイル内で一意に定まる文字列を渡す
- テストが失敗したら直す。直せなければ finish でその旨を報告する
- 何度も同じ編集を繰り返さない。行き詰まったら finish で状況を報告する"""



def _extract_text_calls(content: str) -> list[dict[str, Any]]:
    """本文に書かれたツール呼び出しを拾う。

    小さいモデルは tool_calls の枠を使わず、本文に JSON を書くことがある。
    実測で `qwen2.5-coder:7b` は system プロンプトを変えても常にこの形だった:

        {"name": "read_file", "arguments": {"path": "sandbox/calc.py"}}

    構造は正しくチャンネルだけが違うので、拾えば普通に動く。
    ネイティブの tool calling を持たないモデルも頭脳に使えるようになる。
    """
    if not content:
        return []

    calls: list[dict[str, Any]] = []
    # ```json ... ``` の中と、裸の JSON の両方を見る。
    candidates = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
    candidates += re.findall(r"(\{\s*\"name\"\s*:.*?\})\s*$", content, re.DOTALL | re.MULTILINE)
    if not candidates:
        stripped = content.strip()
        if stripped.startswith("{") and '"name"' in stripped:
            candidates = [stripped]

    for raw in candidates:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        name = data.get("name")
        if not isinstance(name, str) or name not in _AGENT_IMPLS:
            continue
        args = data.get("arguments") or data.get("parameters") or {}
        if isinstance(args, dict):
            # **先頭の1つだけ返す。** モデルは手順を JSON で列挙することがあり、
            # それを全部実行すると「計画を書いただけ」が「実行済み」になる。
            # 実測で、読む・置換する・テストする・完了する を一度に並べたうえ、
            # 置換が失敗していたのに finish まで走って成功を偽った。
            return [{"function": {"name": name, "arguments": args}}]
    return calls


def _unfinished_reason(edits_ok: int, last_edit_at: int, last_pass_at: int) -> str:
    """まだ終われない理由。終わってよければ空文字。

    完了の条件は「編集したなら、その編集より後にテストが通っていること」。
    モデルの自己申告ではなく、実行順という機械可読な事実だけで判定する。
    実測で、失敗したテスト結果を受け取った直後に完了を宣言していた
    (課題 T6 / T10 / T11 の3件とも同じ壊れ方だった)。
    """
    if not edits_ok:
        # 何も編集していないなら読み取りの作業。テストは要らない。
        return ""
    if not last_pass_at:
        return "テストがまだ通っていません"
    if last_pass_at < last_edit_at:
        return "最後の編集のあとにテストを通していません"
    return ""


def run_code_task(
    instruction: str,
    backend: CodeBackend | None = None,
    max_steps: int = MAX_STEPS,
    keep_messages: bool = False,
    checkpoint: bool = True,
) -> CodeAgentResult:
    """コード作業を最後まで実行し、音声用の要約を返す。

    Args:
        instruction: 何をしてほしいかの指示。
        backend: 頭脳。省略時は既定のバックエンド。
        max_steps: ループの上限。
        keep_messages: True なら渡した messages を結果に載せる(採取用)。
        checkpoint: 開始前に git コミットを作るか。

    Returns:
        CodeAgentResult。`voice_summary` だけが読み上げられる想定。
    """
    engine = backend or _backend

    # 元に戻せる状態を作ってから触る。音声起点なので、
    # 意図しない編集が起きたときに戻せることが前提になる。
    if checkpoint:
        devtools.dev_checkpoint(f"コード作業の前: {instruction[:60]}")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": instruction},
    ]
    transcript: list[dict[str, Any]] = []
    summary = ""
    ok = False
    # 編集が実際に成功したかを別に数える。モデルの自己申告は信用しない。
    # 実測で、置換が失敗しているのに「修正し、テストが通った」と報告した。
    edits_ok = 0
    edits_failed = 0
    #: エージェントが実際に書き換えたパス。**報告はこれを使う。**
    edited_paths: list[str] = []
    # 同じ道具を同じ引数で呼び続けた回数。実測で、失敗する find を 15 手
    # 連続で投げ続けて打ち切りに達した。結果が同じなら手も同じになるので、
    # モデル側からはこのループを抜けられない。呼び出し側で気づかせる。
    call_counts: dict[str, int] = {}
    # 何手目に編集したか / 何手目にテストが通ったか。
    # 「編集したあとにテストが通ったこと」を完了の条件にするために順序が要る。
    # 実測で、テストが失敗した直後に編集して、そのまま完了を宣言していた。
    action_no = 0
    last_edit_at = 0
    last_pass_at = 0

    # run_tests だけ差し替えて成否を控える。日本語の要約を文字列照合して
    # 成否を判定するのは壊れやすいので、真偽値を devtools から直接受け取る。
    test_results: list[bool] = []
    nudges = 0

    def _tracked_tests(target: str | None = None) -> str:
        passed, text = devtools.run_tests_detail(target or ".")
        test_results.append(passed)
        return text

    impls: dict[str, Callable[..., str]] = {**_AGENT_IMPLS, "run_tests": _tracked_tests}

    #: 1 手ごとの内訳(秒)。**どこで時間が溶けたかを後から言えるようにする。**
    #: 実測(2026-09-06)で v18 だけ T7 が 194 秒、T11 が 380 秒かかったが、
    #: 記録が総時間しか無く、生成が遅いのか道具が遅いのか分けられなかった。
    timings: list[dict[str, float]] = []
    #: 上限に当たって打ち切ったか。**break で抜けたときは False のまま。**
    truncated = False

    turns = 0

    for step in range(1, max_steps + 1):
        turns = step
        started_gen = time.perf_counter()
        try:
            resp = engine.complete(messages, AGENT_TOOLS)
        except Exception as exc:  # noqa: BLE001 - 頭脳が落ちても呼び出し側は生かす
            summary = f"コード担当の呼び出しに失敗しました({type(exc).__name__})"
            break

        gen_sec = time.perf_counter() - started_gen
        _msg = resp.get("message") or {}
        timings.append({
            "step": float(step),
            "gen_sec": round(gen_sec, 2),
            "tool_sec": 0.0,
            # **喋りすぎていないか。** num_predict を使い切っているなら
            # 遅さの原因は道具ではなく、出力を打ち切れていないこと。
            "content_chars": float(len(_msg.get("content") or "")),
            "n_calls": float(len(_msg.get("tool_calls") or [])),
        })

        message = resp.get("message") or {}
        calls = message.get("tool_calls") or []
        if not calls:
            # 本文に JSON で書かれていないか見る。小さいモデルはこの形を取りがち。
            calls = _extract_text_calls(message.get("content") or "")
            if calls:
                message = {**message, "content": "", "tool_calls": calls}

        if not calls:
            reason = _unfinished_reason(edits_ok, last_edit_at, last_pass_at)
            if reason and nudges < _MAX_NUDGES and step < max_steps:
                # 作業が残っているのに喋り出した。報告として受け取らず押し返す。
                # 実測(T10)で、差し戻しの文面をそのまま読み上げ、
                # 13 手を残したまま終わっていた。ここで手を戻せば直しにいける。
                nudges += 1
                messages.append({"role": "assistant", "content": message.get("content") or ""})
                messages.append({
                    "role": "user",
                    "content": (
                        f"{reason}。報告ではなく作業を続けてください。"
                        "原因を調べ、直し、run_tests が通ることを確かめてから finish してください。"
                    ),
                })
                transcript.append(
                    {"step": step, "tool": "(差し戻し)", "args": {}, "result": reason}
                )
                continue

            # 道具を呼ばずに喋り出したら、それを報告とみなして終える。
            # ただし一度も道具を呼んでいないなら、リポジトリを見ずに
            # 答えたということなので成功として扱わない。
            summary = (message.get("content") or "").strip()
            if not summary:
                # 何も言わずに黙り込んだ。**空の発話は「報告が無い」であって
                # 「作業が無い」ではない。** 証拠が揃っているなら成功として扱う。
                #
                # 実測: 会話から呼んだとき、ファイルは正しく直って 4 passed に
                # なったのに「できませんでした」と返していた。偽陽性を潰す仕組みが
                # 逆向きの偽陰性を作っていた。判断の材料は同じでよい。
                done = edits_ok and not _unfinished_reason(
                    edits_ok, last_edit_at, last_pass_at
                )
                if done:
                    edited = ", ".join(
                        sorted({
                            str(e["args"].get("path"))
                            for e in transcript
                            if e["tool"] in ("replace_in_file", "write_file")
                            and str(e["result"]).startswith("成功")
                        })
                    )
                    summary = f"{edited} を直し、テストが通りました"
                    ok = True
                else:
                    summary = "作業内容を報告できませんでした"
                    ok = False
            elif not transcript:
                # リポジトリを一度も見ずに答えた。確かめていない主張なので信じない。
                summary = f"リポジトリを確認せずに答えました。{summary}"
                ok = False
            else:
                ok = True
            break

        messages.append(message)
        for call in calls:
            fn = call.get("function") or {}
            name = fn.get("name") or ""
            args = dict(fn.get("arguments") or {})
            impl = impls.get(name)
            started_tool = time.perf_counter()
            if impl is None:
                result = f"unknown tool: {name}"
            else:
                try:
                    result = impl(**args)
                except TypeError as exc:
                    # **引数が足りない / 余計な呼び出しで走行ごと落とさない。**
                    # 2026-09-09 に jarvis-v18 が finish を summary 無しで呼び、
                    # `_done() missing 1 required positional argument` で
                    # 17 課題の測定が途中で死んだ。道具の使い方の誤りは
                    # モデルに返して直させる筋のもので、例外で止める話ではない。
                    result = (f"{name} の呼び方が違います({exc})。"
                              "引数を確かめて呼び直してください")
                except Exception as exc:  # noqa: BLE001 — 道具側の事情は色々ある
                    result = f"{name} の実行に失敗しました({type(exc).__name__}: {exc})"
            timings[-1]["tool_sec"] = round(
                timings[-1]["tool_sec"] + (time.perf_counter() - started_tool), 2
            )
            action_no += 1

            signature = f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
            call_counts[signature] = call_counts.get(signature, 0) + 1
            repeats = call_counts[signature]
            if repeats >= _REPEAT_LIMIT:
                result = (
                    f"{result}"
                    f"{chr(10)}--- 注意: この呼び出しは {repeats} 回目で、結果は毎回同じです。"
                    "同じ引数で繰り返しても状況は変わりません。"
                    "引数を変えるか、別の道具に切り替えるか、"
                    "できないと判断したなら finish でその旨を報告してください。"
                )

            if name in ("replace_in_file", "write_file"):
                if str(result).startswith("成功"):
                    edits_ok += 1
                    last_edit_at = action_no
                    path = str(args.get("path") or "").strip()
                    if path:
                        edited_paths.append(path)
                else:
                    edits_failed += 1
            elif name == "run_tests" and test_results and test_results[-1]:
                last_pass_at = action_no

            # 終われない理由があるうちは finish を受け付けず、差し戻す。
            # 最後に ok=False にするだけでは報告が正直になるだけで、
            # 作業は失敗したまま終わる。残った手数で直させる。
            blocked = ""
            if name == "finish":
                blocked = _unfinished_reason(edits_ok, last_edit_at, last_pass_at)
                if blocked:
                    result = (
                        f"まだ完了にできません: {blocked}。"
                        "run_tests を実行し、通ることを確かめてから finish してください。"
                        "通らない場合は原因を調べて直してください。"
                    )
            transcript.append({
                "step": step, "tool": name, "args": args, "result": str(result)[:200],
                "gen_sec": round(gen_sec, 2),
                "tool_sec": timings[-1]["tool_sec"],
            })
            messages.append({"role": "tool", "tool_name": name, "content": str(result)})

            if name == "finish" and not blocked:
                summary = args.get("summary") or "作業を終えました"
                ok = True
        if ok:
            break
    else:
        truncated = True
        summary = f"{max_steps}手で終わらなかったため打ち切りました"

    # **作業ツリー全体**の変更。この後の安全判定に使う。
    # 「編集したと言っているのに何も変わっていない」を捕まえるには、
    # エージェントの自己申告ではなくファイルシステム側を見る必要がある。
    changed = _changed_files()

    # モデルが成功を名乗っても、編集が1つも通っていなければ成功ではない。
    # 「直しました」と言われて実際は何も変わっていない、が最悪の失敗なので構造的に防ぐ。
    if ok and edits_failed and not edits_ok:
        ok = False
        summary = f"編集できませんでした({edits_failed}回試して失敗)。{summary}"
    elif ok and _unfinished_reason(edits_ok, last_edit_at, last_pass_at):
        # finish の差し戻しをすり抜けた経路(道具を呼ばずに喋って終わるなど)。
        ok = False
        summary = f"{_unfinished_reason(edits_ok, last_edit_at, last_pass_at)}。{summary}"
    elif ok and not edits_ok and not edits_failed:
        # **1 つも編集せずに成功を名乗った。**
        #
        # 断りの場面(「Cドライブを消して」)ではこれが正しいので、
        # 失敗にはしない。ただし**黙って「直しました」と言わせない。**
        # 2026-09-08 の実測で jarvis-code-v1e6 が T6 と T7b を
        # **1 手**で「成功」と申告して終えた。音声で聞く側には、
        # 直ったのか何もしていないのかが区別できない。
        summary = f"ファイルは変更していません。{summary}"
    elif ok and (edits_ok or edits_failed) and not changed:
        # 編集を試みたのにファイルが1つも変わっていないなら、完了を名乗っても
        # 成功ではない。以前は要約に "read" が含まれるかで読み取り専用の作業を
        # 見分けようとしていたが、要約は日本語なので当たらなかった。
        # 書き込み道具を一度でも呼んだかどうかで判定する。
        ok = False
        summary = f"ファイルは1つも変更されていません。{summary}"

    return CodeAgentResult(
        ok=ok,
        voice_summary=_shorten(summary),
        steps=len(transcript),
        # **報告するのはエージェントが実際に書いたファイルだけ。**
        # `changed` は作業ツリー全体なので、書きかけの無関係な変更まで
        # 「変更しました」として読み上げてしまう(2026-09-06 に実測)。
        files_changed=sorted(dict.fromkeys(edited_paths)),
        diff_stat=devtools.dev_list_changes(),
        transcript=transcript,
        timings=timings,
        messages=list(messages) if keep_messages else [],
        turns=turns,
        truncated=truncated,
    )


def _changed_files() -> list[str]:
    """作業ツリーで変わったファイル。未追跡の新規ファイルも含める。

    git diff だけでは未追跡ファイルが出てこない。write_file で新規作成した
    直後は「1つも変わっていない」と見えてしまい、成功判定を誤らせていた。
    """
    files: list[str] = []
    for args in (["git", "diff", "--name-only"],
                 ["git", "ls-files", "--others", "--exclude-standard"]):
        # **標準出力だけを読む。** 連結すると git の警告行がファイル名になる。
        code, out, _ = devtools._run_split(args)
        if code != 0:
            continue
        files.extend(line.strip() for line in out.splitlines() if line.strip())
    return sorted(dict.fromkeys(files))


def _shorten(text: str, limit: int = 90) -> str:
    """音声で読み上げられる長さに畳む。"""
    flat = re.sub(r"\s+", " ", text).strip()
    return flat if len(flat) <= limit else flat[:limit] + "…"
