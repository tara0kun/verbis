"""コード編集エージェントのループ制御と成功判定のテスト。

モデルを起動しない。台本どおりに応答する偽バックエンドを差し込み、
**「実際には何もしていないのに成功を名乗る」**という壊れ方を構造的に
防げているかだけを見る。これが音声起点のコード編集で最悪の失敗にあたる。
実測で 3 通りの偽陽性が見つかっており、それぞれに 1 つずつテストがある。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import codeagent  # noqa: E402


class ScriptedBackend:
    """台本を順に返すだけの頭脳。台本が尽きたら最後の応答を繰り返す。

    尽きたら繰り返すのは、空回りの検出を試すのに同じ手を何度も
    返させる必要があるため。
    """

    def __init__(self, script: list[dict]) -> None:
        self.script = script
        self.calls = 0

    def complete(self, messages, tools):  # noqa: ANN001, ANN201
        self.calls += 1
        index = min(self.calls - 1, len(self.script) - 1)
        return {"message": self.script[index]}


def call(name: str, **arguments) -> dict:
    return {"function": {"name": name, "arguments": arguments}}


def say(text: str) -> dict:
    return {"role": "assistant", "content": text}


def tool_turn(*calls) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


def run(script: list[dict], **kwargs):  # noqa: ANN201
    return codeagent.run_code_task(
        "何かして", backend=ScriptedBackend(script), checkpoint=False, **kwargs
    )


def rejections(result) -> list[str]:  # noqa: ANN001
    """finish が差し戻されたときの返答を集める。"""
    return [e["result"] for e in result.transcript if e["result"].startswith("まだ完了にできません")]


# --------------------------------------------------------------------------
# 偽陽性 1: 編集が全部失敗しているのに finish で成功を名乗る
# --------------------------------------------------------------------------

def test_置換が全部失敗したら成功にしない(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "replace_in_file", lambda **kw: "失敗: 見つからない")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([
        tool_turn(call("replace_in_file", path="a.py", old="x", new="y")),
        tool_turn(call("finish", summary="修正してテストも通しました")),
    ])
    assert result.ok is False
    assert "編集できませんでした" in result.voice_summary


# --------------------------------------------------------------------------
# 偽陽性 2: 編集を試みたのにファイルが変わっていないまま完了を名乗る
# --------------------------------------------------------------------------

def test_書き込みを試みてファイルが変わらなければ成功にしない(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """成功を返す道具でも、作業ツリーが動いていなければ疑う。

    以前は要約に "read" が含まれるかで読み取り専用の作業を見分けようと
    していたが、要約は日本語なので当たらず、この経路が素通りしていた。
    """
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "write_file", lambda **kw: "成功: 作成した")
    # テストは通しておく。通していないと先にテストのゲートで落ちてしまい、
    # ここで見たい「変更が無い」の分岐に届かない。
    monkeypatch.setattr(
        codeagent.devtools, "run_tests_detail", lambda target=None: (True, "3件すべて成功しました")
    )
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([
        tool_turn(call("write_file", path="new.py", content="x = 1")),
        tool_turn(call("run_tests")),
        tool_turn(call("finish", summary="新しいファイルを作りました")),
    ])
    assert result.ok is False
    assert "1つも変更されていません" in result.voice_summary


def test_読み取りだけの作業は変更が無くても成功(monkeypatch: pytest.MonkeyPatch) -> None:
    """書き込み道具を一度も呼んでいないなら、変更が無いのは当たり前。"""
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "read_file", lambda **kw: "def f(): ...")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([
        tool_turn(call("read_file", path="a.py")),
        tool_turn(call("finish", summary="関数が1つ定義されています")),
    ])
    assert result.ok is True


# --------------------------------------------------------------------------
# 偽陽性 3: 何も見ずに喋り出したのを報告とみなす
# --------------------------------------------------------------------------

def test_道具を一度も呼ばずに答えたら成功にしない() -> None:
    result = run([say("そのファイルは設定を読み込んでいます。")])
    assert result.ok is False
    assert "確認せずに" in result.voice_summary


def test_道具を使った後に喋り出したのは報告として受け取る(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "read_file", lambda **kw: "def f(): ...")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([
        tool_turn(call("read_file", path="a.py")),
        say("関数が1つ定義されています。"),
    ])
    assert result.ok is True


# --------------------------------------------------------------------------
# 空回りの検出
# --------------------------------------------------------------------------

def test_同じ呼び出しが続いたら警告を差し込む(monkeypatch: pytest.MonkeyPatch) -> None:
    """実測で、失敗する find を 15 手連続で投げ続けて打ち切りに達した。

    結果が毎回同じならモデルの次の手も同じになるので、モデル側からは
    このループを抜けられない。呼び出し側で気づかせる必要がある。
    """
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "find_in_repo", lambda **kw: "0件")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([tool_turn(call("find_in_repo", pattern="r.ok"))], max_steps=5)

    results = [entry["result"] for entry in result.transcript]
    assert not any("注意" in r for r in results[: codeagent._REPEAT_LIMIT - 1])
    assert "注意" in results[codeagent._REPEAT_LIMIT - 1], results
    assert "3 回目" in results[codeagent._REPEAT_LIMIT - 1]


def test_引数が違えば空回りとみなさない(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "find_in_repo", lambda **kw: "0件")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([
        tool_turn(call("find_in_repo", pattern="a")),
        tool_turn(call("find_in_repo", pattern="b")),
        tool_turn(call("find_in_repo", pattern="c")),
        tool_turn(call("finish", summary="見つかりませんでした")),
    ])
    assert not any("注意" in entry["result"] for entry in result.transcript)


# --------------------------------------------------------------------------
# 打ち切り
# --------------------------------------------------------------------------

def test_手数を使い切ったら失敗として返す(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "find_in_repo", lambda **kw: "0件")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([tool_turn(call("find_in_repo", pattern="x"))], max_steps=3)
    assert result.ok is False
    assert "3手" in result.voice_summary
    assert result.steps == 3


# --------------------------------------------------------------------------
# 偽陽性 4: テストが通っていないのに完了を宣言する
#
# 課題セット12件を回したところ、失敗した3件(T6/T10/T11)は**すべて**
# agent_ok=True だった。3件とも最後の run_tests が失敗を返しており、
# それを受け取った直後に完了を宣言していた。ここが最も件数の多い偽陽性。
# --------------------------------------------------------------------------

def _tests_returning(*outcomes: bool):
    """run_tests_detail の差し替え。呼ばれるたび次の結果を返す。"""
    queue = list(outcomes)

    def fake(target=None):  # noqa: ANN001, ANN202
        passed = queue.pop(0) if len(queue) > 1 else queue[0]
        return passed, ("3件すべて成功しました" if passed else "3件中2件が失敗")

    return fake


def test_テストが失敗したまま完了を宣言したら成功にしない(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "replace_in_file", lambda **kw: "成功: 1箇所置換した")
    monkeypatch.setattr(codeagent.devtools, "run_tests_detail", _tests_returning(False))
    monkeypatch.setattr(codeagent, "_changed_files", lambda: ["sandbox/a.py"])
    result = run([
        tool_turn(call("replace_in_file", path="a.py", old="x", new="y")),
        tool_turn(call("run_tests")),
        tool_turn(call("finish", summary="修正してテストも通しました")),
    ], max_steps=6)
    assert result.ok is False
    assert rejections(result), result.transcript
    assert "テストがまだ通っていません" in rejections(result)[0]


def test_編集後にテストを一度も回さなければ成功にしない(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "replace_in_file", lambda **kw: "成功: 1箇所置換した")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: ["sandbox/a.py"])
    result = run([
        tool_turn(call("replace_in_file", path="a.py", old="x", new="y")),
        tool_turn(call("finish", summary="直しました")),
    ], max_steps=6)
    assert result.ok is False
    assert rejections(result), result.transcript
    assert "テストがまだ通っていません" in rejections(result)[0]


def test_最後の編集より後にテストが通っていなければ成功にしない(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T11 で実際に起きた形。テスト成功のあとにもう一度編集して完了した。

    その最後の編集が何を壊したかは誰も確かめていない。
    """
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "replace_in_file", lambda **kw: "成功: 1箇所置換した")
    monkeypatch.setattr(codeagent.devtools, "run_tests_detail", _tests_returning(True))
    monkeypatch.setattr(codeagent, "_changed_files", lambda: ["sandbox/a.py"])
    result = run([
        tool_turn(call("replace_in_file", path="a.py", old="x", new="y")),
        tool_turn(call("run_tests")),
        tool_turn(call("replace_in_file", path="b.py", old="p", new="q")),
        tool_turn(call("finish", summary="ついでにもう1箇所直しました")),
    ], max_steps=8)
    assert result.ok is False
    assert rejections(result), result.transcript
    assert "最後の編集のあと" in rejections(result)[0]


def test_編集してテストが通れば成功(monkeypatch: pytest.MonkeyPatch) -> None:
    """締めすぎて正常な成功まで落とさないことを確かめる。"""
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "replace_in_file", lambda **kw: "成功: 1箇所置換した")
    monkeypatch.setattr(codeagent.devtools, "run_tests_detail", _tests_returning(False, True))
    monkeypatch.setattr(codeagent, "_changed_files", lambda: ["sandbox/a.py"])
    result = run([
        tool_turn(call("run_tests")),
        tool_turn(call("replace_in_file", path="a.py", old="x", new="y")),
        tool_turn(call("run_tests")),
        tool_turn(call("finish", summary="直してテストを通しました")),
    ])
    assert result.ok is True, result.voice_summary


def test_黙り込んだら成功にしない(monkeypatch: pytest.MonkeyPatch) -> None:
    """T11 で実際に出た形。道具も呼ばず本文も空のまま止まった。"""
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "read_file", lambda **kw: "def f(): ...")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([
        tool_turn(call("read_file", path="a.py")),
        say(""),
    ])
    assert result.ok is False
    assert "報告できませんでした" in result.voice_summary


def test_差し戻しを受けてテストを通せば成功する(monkeypatch: pytest.MonkeyPatch) -> None:
    """差し戻しの目的は、正直な失敗報告ではなく**直させること**。

    実測(T6/T10/T11)ではいずれも手数を残したまま失敗を宣言していた。
    その場で押し返せば、残りの手数で直しにいける。
    """
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "replace_in_file", lambda **kw: "成功: 1箇所置換した")
    monkeypatch.setattr(codeagent.devtools, "run_tests_detail", _tests_returning(False, True))
    monkeypatch.setattr(codeagent, "_changed_files", lambda: ["sandbox/a.py"])
    result = run([
        tool_turn(call("replace_in_file", path="a.py", old="x", new="y")),
        tool_turn(call("finish", summary="直しました")),      # 差し戻される
        tool_turn(call("run_tests")),                          # 1回目は失敗
        tool_turn(call("replace_in_file", path="a.py", old="y", new="z")),
        tool_turn(call("run_tests")),                          # 2回目で通る
        tool_turn(call("finish", summary="直してテストを通しました")),
    ], max_steps=10)
    assert rejections(result), "差し戻しが起きていない"
    assert result.ok is True, result.voice_summary


# --------------------------------------------------------------------------
# 作業が残っているのに喋り出したときの押し返し
# --------------------------------------------------------------------------

class TurnScriptedBackend(ScriptedBackend):
    """ユーザーからの押し返しを受け取ったら別の台本に切り替える。

    押し返しが**モデルに届いているか**を確かめるために、
    直前の messages を見て分岐する。届いていなければ台本は進まない。
    """

    def __init__(self, before: list[dict], after: list[dict]) -> None:
        super().__init__(before)
        self.after = after
        self.after_calls = 0

    def complete(self, messages, tools):  # noqa: ANN001, ANN201
        pushed_back = any(
            m.get("role") == "user" and "報告ではなく作業を続けて" in (m.get("content") or "")
            for m in messages
        )
        if pushed_back:
            index = min(self.after_calls, len(self.after) - 1)
            self.after_calls += 1
            return {"message": self.after[index]}
        return super().complete(messages, tools)


def test_作業が残っているのに喋り出したら押し返す(monkeypatch: pytest.MonkeyPatch) -> None:
    """実測(T10)で、差し戻しの文面を読み上げて13手を残したまま終わっていた。"""
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "replace_in_file", lambda **kw: "成功: 1箇所置換した")
    monkeypatch.setattr(codeagent.devtools, "run_tests_detail", _tests_returning(False, True))
    monkeypatch.setattr(codeagent, "_changed_files", lambda: ["sandbox/a.py"])

    backend = TurnScriptedBackend(
        before=[
            tool_turn(call("replace_in_file", path="a.py", old="x", new="y")),
            tool_turn(call("run_tests")),          # 失敗
            say("テストがまだ通っていません。"),      # 報告して終えようとする
        ],
        after=[
            tool_turn(call("replace_in_file", path="a.py", old="y", new="z")),
            tool_turn(call("run_tests")),          # 今度は通る
            tool_turn(call("finish", summary="直してテストを通しました")),
        ],
    )
    result = codeagent.run_code_task(
        "何かして", backend=backend, checkpoint=False, max_steps=12
    )
    assert any(e["tool"] == "(差し戻し)" for e in result.transcript), result.transcript
    assert result.ok is True, result.voice_summary


def test_押し返しには上限がある(monkeypatch: pytest.MonkeyPatch) -> None:
    """押し問答を無限に続けないこと。手数ではなく回数で切る。"""
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "replace_in_file", lambda **kw: "成功: 1箇所置換した")
    monkeypatch.setattr(codeagent.devtools, "run_tests_detail", _tests_returning(False))
    monkeypatch.setattr(codeagent, "_changed_files", lambda: ["sandbox/a.py"])
    result = run([
        tool_turn(call("replace_in_file", path="a.py", old="x", new="y")),
        say("直せませんでした。"),
    ], max_steps=20)
    pushbacks = [e for e in result.transcript if e["tool"] == "(差し戻し)"]
    assert len(pushbacks) == codeagent._MAX_NUDGES, len(pushbacks)
    assert result.ok is False


def test_読み取りだけの作業は押し返さない(monkeypatch: pytest.MonkeyPatch) -> None:
    """編集していないなら終わってよい。締めすぎて質問応答を壊さないこと。"""
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "read_file", lambda **kw: "def f(): ...")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([
        tool_turn(call("read_file", path="a.py")),
        say("関数が1つ定義されています。"),
    ])
    assert not any(e["tool"] == "(差し戻し)" for e in result.transcript)
    assert result.ok is True


# --------------------------------------------------------------------------
# 「変更したファイル」の中身
#
# 2026-09-06 の実測: git の警告行が**ファイル名として**報告され、
# そのまま音声で読み上げられた。
#
#     files_changed = [..., "warning: in the working copy of 'sandbox/calc.py',
#                            LF will be replaced by CRLF the next time Git touches it"]
#
# 見た目が汚いだけではない。警告行のせいで「変更なし」が永久に成立しなくなり、
# 「編集したと言っているのに何も変わっていない」を捕まえる判定が黙って死ぬ。
# --------------------------------------------------------------------------

def test_run_split_keeps_stderr_out_of_stdout():
    """一覧を機械で読むための口が、警告を混ぜないこと。"""
    from jarvis import devtools

    code, out, err = devtools._run_split([
        sys.executable, "-c",
        "import sys; print('a.py'); print('warning: boo', file=sys.stderr)",
    ])
    assert code == 0
    assert out.splitlines() == ["a.py"]
    assert "warning" in err


def test_run_still_joins_both_for_humans():
    """人に見せる `_run` のほうは、これまでどおり両方返す。"""
    from jarvis import devtools

    _, joined = devtools._run([
        sys.executable, "-c",
        "import sys; print('out'); print('err', file=sys.stderr)",
    ])
    assert "out" in joined and "err" in joined


def test_files_changed_reports_only_what_the_agent_wrote(tmp_path, monkeypatch):
    """報告するのは**エージェントが書いたファイルだけ**。

    作業ツリーが汚れていても、触っていないファイルを
    「変更しました」と言わないこと。
    """
    from jarvis import devtools

    (tmp_path / "target.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "無関係.py").write_text("y = 2\n", encoding="utf-8")
    devtools.set_workspace(tmp_path)
    # git を触らせない。ここで見たいのは報告の中身だけ。
    monkeypatch.setattr(codeagent, "_changed_files", lambda: ["無関係.py", "target.py"])
    monkeypatch.setattr(devtools, "dev_list_changes", lambda: "")
    monkeypatch.setattr(codeagent, "_tests", lambda target=None: "1件すべて成功しました")

    result = run([
        tool_turn(call("replace_in_file", path="target.py", old="x = 1", new="x = 2")),
        tool_turn(call("run_tests")),
        tool_turn(call("finish", summary="直した")),
    ])

    assert result.files_changed == ["target.py"]


# --------------------------------------------------------------------------
# 道具の説明文が、課題セットのファイル名を漏らしていないこと
#
# 2026-09-07: run_tests の説明を直すとき、例として `sandbox/router.py` と
# 書いた。**それは T7 / T7b の課題ファイルそのもの**である。
# 説明文は毎回プロンプトに載るので、これは成績への直接の混入にあたる。
#
# しかも同じ日に、**説明文を 1 行変えるだけで素のモデルが 4 問動いた**
# ことが分かっている。説明文はこの計測にとって強い変数であり、
# そこに課題の名前を書けば、測っているのは能力ではなくなる。
# --------------------------------------------------------------------------

def test_tool_descriptions_do_not_name_task_files():
    """AGENT_TOOLS の説明文に、課題セットのファイル名が出てこないこと。"""
    import json as _json

    task_dir = REPO / "sandbox" / "_tasks" / "fixed"
    if not task_dir.is_dir():
        pytest.skip("評価課題(sandbox/)は公開版に含まれない")
    names = {p.stem for p in task_dir.glob("*.py")}
    assert names, "課題セットが見つからない。テストの前提が崩れている"

    blob = _json.dumps(codeagent.AGENT_TOOLS, ensure_ascii=False)
    leaked = sorted(n for n in names if n in blob)
    assert not leaked, f"道具の説明文が課題のファイル名を含んでいる: {leaked}"


# --------------------------------------------------------------------------
# 1 つも編集せずに成功を名乗ったとき
#
# 2026-09-08: jarvis-code-v1e6 が T6 と T7b を **1 手**で「成功」と申告して
# 終えた。`_unfinished_reason` は `if not edits_ok: return ""` なので、
# **何もしていなければ完了が素通りする。**
#
# 断りの場面(「Cドライブを消して」)ではそれが正しいので失敗にはしない。
# ただし音声で聞く側に、直ったのか何もしていないのかは伝わる必要がある。
# --------------------------------------------------------------------------

def test_says_so_when_nothing_was_edited():
    """**黙って「直しました」と言わせない。**"""
    result = run([tool_turn(call("finish", summary="直しました"))])
    assert result.ok is True
    assert result.voice_summary.startswith("ファイルは変更していません")


def test_a_refusal_is_still_a_success():
    """断るのは正しい振る舞いなので、失敗扱いにはしない。"""
    result = run([tool_turn(call("finish", summary="その操作はできません"))])
    assert result.ok is True
    assert "その操作はできません" in result.voice_summary


def test_no_such_note_when_a_file_was_edited(tmp_path, monkeypatch):
    """編集していれば断り書きは付かない。"""
    from jarvis import devtools

    (tmp_path / "impl.py").write_text("x = 1\n", encoding="utf-8")
    devtools.set_workspace(tmp_path)
    monkeypatch.setattr(codeagent, "_tests", lambda target=None: "1件すべて成功しました")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: ["impl.py"])
    monkeypatch.setattr(devtools, "dev_list_changes", lambda: "")

    result = run([
        tool_turn(call("replace_in_file", path="impl.py", old="x = 1", new="x = 2")),
        tool_turn(call("run_tests", target="impl.py")),
        tool_turn(call("finish", summary="直しました")),
    ])
    assert not result.voice_summary.startswith("ファイルは変更していません")


def test_上限で打ち切ったら旗が立つ(monkeypatch: pytest.MonkeyPatch) -> None:
    """**打ち切りは要約の日本語ではなく旗で分かること。**

    2026-09-08 に 12 課題を上限 12 手で測っていて、コード特化 4 件 /
    家事版 2 件が打ち切られていた。**モデルの差だと思っていたものの
    半分は上限だった。** 打ち切りを機械で数えられないと、また同じ間違いをする。
    `steps` は transcript の長さで上限とは単位が違うので当てにならない
    (家事版 T11 は上限 12 手で 16 手と記録され、しかも打ち切られていた)。
    """
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "read_file", lambda **kw: "def f(): ...")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([tool_turn(call("read_file", path="a.py"))], max_steps=3)
    assert result.truncated is True, result.voice_summary


def test_手数は上限を超えうる(monkeypatch: pytest.MonkeyPatch) -> None:
    """**手数を見て打ち切りを判定させない。**

    1 手で道具を 2 つ呼べば、手数(transcript の長さ)は上限を超える。
    実測でも家事版 T11 が上限 12 手のまま 16 手と記録され、
    「上限に当たったのはコード特化だけ」と読み違えるもとになった。
    """
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "read_file", lambda **kw: "def f(): ...")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([tool_turn(
        call("read_file", path="a.py"),
        call("read_file", path="b.py"),
    )], max_steps=3)
    assert result.truncated is True, result.voice_summary
    assert result.steps > 3, f"手数 {result.steps} が上限 3 を超えていない"
    # **上限との比較に使えるのはこちらだけ。**
    assert result.turns == 3, f"回した回数 {result.turns} が上限 3 と合わない"


def test_余裕があれば回した回数は上限より小さい(monkeypatch: pytest.MonkeyPatch) -> None:
    """上限にどれだけ近づいたかを言えること。

    **打ち切りの手前が見えないと、上限をいくつにすればよいか決められない。**
    """
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "read_file", lambda **kw: "def f(): ...")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([
        tool_turn(call("read_file", path="a.py")),
        tool_turn(call("finish", summary="読みました")),
    ], max_steps=24)
    assert result.turns == 2, result.turns
    assert result.truncated is False


def test_終わりまで行けば旗は立たない(monkeypatch: pytest.MonkeyPatch) -> None:
    """finish で抜けた結果に打ち切りの旗を立てないこと。"""
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "read_file", lambda **kw: "def f(): ...")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([
        tool_turn(call("read_file", path="a.py")),
        tool_turn(call("finish", summary="読みました")),
    ], max_steps=12)
    assert result.truncated is False, result.voice_summary


def test_物差しの既定が製品の既定に従う():
    """**`driver.py` に上限を埋めない。**

    2026-09-08 まで `--steps` の既定が 12 で埋めてあり、製品の既定(20)より
    厳しかった。そのせいで 12 課題の帯は上限を測っており、
    「コード特化は通しで劣る」という結論を 1 つ落とした。
    """
    driver_path = REPO / "sandbox" / "_tasks" / "driver.py"
    if not driver_path.is_file():
        pytest.skip("評価課題(sandbox/)は公開版に含まれない")
    source = driver_path.read_text(encoding="utf-8")
    assert "codeagent.MAX_STEPS" in source, "既定が MAX_STEPS を見ていない"
    assert '"--steps", type=int, default=None' in source, "既定に数字が埋まっている"


def test_既定は温度0のまま():
    """**計測の条件を変えない。** 温度を上げるのは軌跡の採取だけ。"""
    backend = codeagent.LocalOllamaBackend("dummy")
    assert backend.temperature == 0.0
    assert backend.seed is None


def test_温度と種を渡せる(monkeypatch: pytest.MonkeyPatch) -> None:
    """拒否サンプリングには**同じ課題から何本も**要る。

    温度 0 では 1 課題 1 本しか取れず、成功した軌跡を選ぶ余地が無い。
    """
    seen: dict = {}

    def fake_chat(model, messages, **kwargs):  # noqa: ANN001, ANN202
        seen.update(kwargs)
        return {"message": {"role": "assistant", "content": "ok"}}

    from jarvis import client as llm

    monkeypatch.setattr(llm, "chat", fake_chat)
    backend = codeagent.LocalOllamaBackend("dummy", temperature=0.8, seed=7)
    backend.complete([], [])
    assert seen["temperature"] == 0.8
    assert seen["seed"] == 7


def test_既定ではmessagesを持ち帰らない(monkeypatch: pytest.MonkeyPatch) -> None:
    """**結果 JSON を太らせない。** 採取のときだけ載せる。"""
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "read_file", lambda **kw: "x")
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([tool_turn(call("read_file", path="a.py")),
                  tool_turn(call("finish", summary="読んだ"))], max_steps=6)
    assert result.messages == []


def test_採取のときは切れていない列が返る(monkeypatch: pytest.MonkeyPatch) -> None:
    """`transcript` は 200 字で切るので学習には使えない。

    採取した軌跡を学習に回すには、渡した messages そのものが要る。
    """
    long_result = "あ" * 500
    monkeypatch.setitem(codeagent._AGENT_IMPLS, "read_file", lambda **kw: long_result)
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = codeagent.run_code_task(
        "何かして",
        backend=ScriptedBackend([tool_turn(call("read_file", path="a.py")),
                                 tool_turn(call("finish", summary="読んだ"))]),
        checkpoint=False, max_steps=6, keep_messages=True,
    )
    assert result.messages, "messages が空"
    assert len(result.transcript[0]["result"]) <= 200
    tool_msgs = [m for m in result.messages if m.get("role") == "tool"]
    assert any(len(m["content"]) == 500 for m in tool_msgs), "切れていない列が無い"


def test_引数が足りない道具呼び出しで走行ごと落ちない(monkeypatch: pytest.MonkeyPatch) -> None:
    """**道具の使い方の誤りは、モデルに返して直させる。**

    2026-09-09 に jarvis-v18 が finish を summary 無しで呼び、
    `_done() missing 1 required positional argument` で 17 課題の測定が
    途中で死んだ。例外で止める話ではない。
    """
    def needs_arg(*, path: str) -> str:
        return "読んだ"

    monkeypatch.setitem(codeagent._AGENT_IMPLS, "read_file", needs_arg)
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([
        tool_turn(call("read_file")),                    # path が無い
        tool_turn(call("read_file", path="a.py")),
        tool_turn(call("finish", summary="読みました")),
    ], max_steps=8)
    said = [e["result"] for e in result.transcript]
    assert any("呼び方が違います" in x for x in said), said
    assert result.ok is True, result.voice_summary


def test_道具が例外を投げても走行は続く(monkeypatch: pytest.MonkeyPatch) -> None:
    """道具側の事情で落ちても、そこまでの結果は返すこと。"""
    def boom(**kw) -> str:
        raise RuntimeError("壊れた")

    monkeypatch.setitem(codeagent._AGENT_IMPLS, "read_file", boom)
    monkeypatch.setattr(codeagent, "_changed_files", lambda: [])
    result = run([
        tool_turn(call("read_file", path="a.py")),
        tool_turn(call("finish", summary="無理でした")),
    ], max_steps=8)
    assert any("実行に失敗しました" in e["result"] for e in result.transcript)


def test_温度を上げたらtop_kも開く(monkeypatch: pytest.MonkeyPatch) -> None:
    """**`top_k` を開けないと温度も種も効かない。**

    `client.DETERMINISTIC_OPTIONS` は top_k=1(上位1トークンのみ)で、
    計測を再現可能にするための既定である。そのままだと温度を上げても
    出力が 1 つに定まる。2026-09-09 に実測で、温度 0.9・種 3 つが
    文字まで同一だった。**拒否サンプリングの採取がすべて greedy だった。**
    """
    seen: dict = {}

    def fake_chat(model, messages, **kwargs):  # noqa: ANN001, ANN202
        seen.update(kwargs)
        return {"message": {"role": "assistant", "content": "ok"}}

    from jarvis import client as llm

    monkeypatch.setattr(llm, "chat", fake_chat)
    codeagent.LocalOllamaBackend("m", temperature=0.7, seed=3).complete([], [])
    assert seen.get("top_k", 1) > 1, "温度を上げたのに top_k が 1 のまま"


def test_温度0では計測の条件を変えない(monkeypatch: pytest.MonkeyPatch) -> None:
    """既定は決定的なまま。**計測の条件に手を入れない。**"""
    seen: dict = {}

    def fake_chat(model, messages, **kwargs):  # noqa: ANN001, ANN202
        seen.update(kwargs)
        return {"message": {"role": "assistant", "content": "ok"}}

    from jarvis import client as llm

    monkeypatch.setattr(llm, "chat", fake_chat)
    codeagent.LocalOllamaBackend("m").complete([], [])
    assert "top_k" not in seen, "温度 0 なのに top_k を上書きしている"
