"""失敗した会話を集める仕組みのテスト。

**学習の的を、想像ではなく実物にするため**の記録層。
学習データを機械生成で 6 回作って一度も手書き 65 件を超えられなかった最大の理由は、
発話をこちらで想像していたことだと見ている。ここに溜まるのは実物。

守りたいのは 3 つ。

1. **既定で無効。** 評価を 1 回流すだけで実ログが汚れるのを防ぐ
2. **秘密情報を集めない。** 学習に入れる前提の記録なので、入り口で落とす
3. **失敗の理由を必ず残す。** 自動の推定は外れるので、
   あとから「確実な印だけ使う」を選べる必要がある
"""

from __future__ import annotations

import ast
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import journal  # noqa: E402


@pytest.fixture(autouse=True)
def _off(tmp_path: pathlib.Path) -> None:
    journal.set_path(None)
    yield
    journal.set_path(None)


# --------------------------------------------------------------------------
# 既定は無効
# --------------------------------------------------------------------------

def test_既定では記録しない() -> None:
    """既定が有効だったら、評価を1回流すだけで実ログが汚れる。"""
    assert journal.is_enabled() is False
    assert journal.record("何か", "応答") is None
    assert journal.mark_last() is None


@pytest.mark.parametrize("name", ["eval/harness.py", "eval/probe.py", "train/eval_hf.py"])
def test_評価系は記録を有効にしない(name: str) -> None:
    source = (REPO / name).read_text(encoding="utf-8")
    assert "journal" not in source, f"{name} が journal を触っている"


# --------------------------------------------------------------------------
# 失敗の判定
# --------------------------------------------------------------------------

def test_道具の失敗を拾う(tmp_path: pathlib.Path) -> None:
    journal.set_path(tmp_path / "j.jsonl")
    turn = journal.record("札幌の天気", "取れませんでした",
                          ["get_weather"], ["札幌の天気は取得できなかった"])
    assert turn.failed is True
    assert turn.reason == "tool_error"


def test_言い直しを拾う(tmp_path: pathlib.Path) -> None:
    """**言い直し = 伝わらなかった。** 言い換えを伴うので完全一致では拾えない。"""
    journal.set_path(tmp_path / "j.jsonl")
    turn = journal.record("さっき話した件、覚えてる?", "見つかりません", [], [],
                          previous_user="さっきの件おぼえてる")
    assert turn.failed is True
    assert turn.reason == "retry"


def test_成功したやり取りは失敗にしない(tmp_path: pathlib.Path) -> None:
    journal.set_path(tmp_path / "j.jsonl")
    turn = journal.record("今何時", "10時5分です。",
                          ["get_current_time"], ["2026年8月24日 10時5分"])
    assert turn.failed is False
    assert turn.reason == ""


def test_無関係な連続発話は言い直しにしない(tmp_path: pathlib.Path) -> None:
    journal.set_path(tmp_path / "j.jsonl")
    turn = journal.record("パスタ茹でるから8分", "計り始めます。", ["set_timer"], ["設定した"],
                          previous_user="今日の天気は")
    assert turn.failed is False


# --------------------------------------------------------------------------
# 明示的な印。いちばん確実な信号。
# --------------------------------------------------------------------------

def test_badで印をつけると理由が上書きされる(tmp_path: pathlib.Path) -> None:
    """自動の推定は外れる。本人が「これは違う」と言ったものは外れない。"""
    journal.set_path(tmp_path / "j.jsonl")
    journal.record("今何時", "10時5分です。", ["get_current_time"], ["10時5分"])
    marked = journal.mark_last("的外れ")
    assert marked.failed is True
    assert marked.reason == "explicit"
    assert marked.note == "的外れ"
    assert journal.summarize()["by_reason"] == {"explicit": 1}


def test_記録が無ければ印をつけられない(tmp_path: pathlib.Path) -> None:
    journal.set_path(tmp_path / "j.jsonl")
    assert journal.mark_last() is None


# --------------------------------------------------------------------------
# privacy
# --------------------------------------------------------------------------

def test_秘密情報は記録しない(tmp_path: pathlib.Path) -> None:
    """学習に入れる前提の記録なので、入り口で落とす。"""
    journal.set_path(tmp_path / "j.jsonl")
    assert journal.record("Amazonのパスワードは abc123", "保存しません") is None
    assert journal.count() == 0


def test_置き場がgitignoreされている() -> None:
    """中身は生活の生ログ。コミットされたら取り返しがつかない。"""
    ignored = (REPO / ".gitignore").read_text(encoding="utf-8")
    assert "logs/" in ignored
    assert journal.DEFAULT_PATH.parent.name == "logs"


def test_空の発話は記録しない(tmp_path: pathlib.Path) -> None:
    journal.set_path(tmp_path / "j.jsonl")
    assert journal.record("   ", "何か") is None


# --------------------------------------------------------------------------
# 積み上げ
# --------------------------------------------------------------------------

def test_理由ごとに数えられる(tmp_path: pathlib.Path) -> None:
    """あとから「確実な印だけ使う」「言い直しも使う」を選び分けるため。"""
    journal.set_path(tmp_path / "j.jsonl")
    journal.record("今何時", "10時です。", ["get_current_time"], ["10時"])
    journal.record("天気は", "取得できなかった", ["get_weather"], ["取得できなかった"])
    journal.record("天気を教えて", "取得できなかった", ["get_weather"], ["取得できなかった"],
                   previous_user="天気は")
    stats = journal.summarize()
    assert stats["total"] == 3
    assert stats["failed"] == 2
    assert set(stats["by_reason"]) <= set(journal.REASONS)


def test_書いたものを読み戻せる(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "j.jsonl"
    journal.set_path(path)
    journal.record("今何時", "10時です。", ["get_current_time"], ["10時"])
    journal.set_path(None)
    turns = journal.load(path)
    assert len(turns) == 1
    assert turns[0].user == "今何時"


# --------------------------------------------------------------------------
# CLI の繋ぎ
# --------------------------------------------------------------------------

def test_CLIが毎ターン記録する() -> None:
    source = (REPO / "jarvis" / "cli.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name) and node.func.value.id == "journal"
    }
    assert {"record", "mark_last", "set_path"} <= calls, calls


def test_CLIにbadコマンドがある() -> None:
    source = (REPO / "jarvis" / "cli.py").read_text(encoding="utf-8")
    assert '"/bad"' in source or '"/bad")' in source or 'startswith("/bad")' in source
    assert "/journal" in source


def test_道具が成功したなら言い直しにしない(tmp_path: pathlib.Path) -> None:
    """同じ話題を続けるとき、発話は当然似る。類似度だけでは区別できない。

    実測: 「タイマー3分」→「タイマー5分」は類似 0.83 で閾値を超えるが、
    これは言い直しではなく**別の依頼**。道具が動いて結果を返したのなら
    伝わっている。
    """
    journal.set_path(tmp_path / "j.jsonl")
    turn = journal.record("タイマー5分", "5分で計ります。",
                          ["set_timer"], ["5分のタイマーを設定した"],
                          previous_user="タイマー3分")
    assert turn.failed is False, turn


def test_道具が失敗していれば言い直しより先に拾う(tmp_path: pathlib.Path) -> None:
    """道具の失敗は事実。推定より確実なので優先する。"""
    journal.set_path(tmp_path / "j.jsonl")
    turn = journal.record("天気を教えて", "取れませんでした",
                          ["get_weather"], ["取得できなかった"],
                          previous_user="天気は")
    assert turn.reason == "tool_error", turn


# --------------------------------------------------------------------------
# 言ったこととやったことの食い違い
#
# **実使用で見つけた。**
#     あなた   歯医者は木曜が休診。覚えといて
#     ジャービス 覚えました。          ← remember_fact を呼んでいない
#
# 保存していないのに「覚えました」と答えた。直後は会話履歴にあるので答えられて
# しまい、再起動して初めて消えていると分かる。同じ会話の前2つは正しく呼んで
# いたので、能力ではなく取りこぼし。
#
# これは推定ではなく**事実の突き合わせ**なので、explicit に次いで確実。
# codeagent の finish ゲート(テストが通るまで完了と言わせない)と同じ考え方。
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("user", "response", "tools", "expected"),
    [
        # 頼まれて、やったと言い、呼んでいない -> 食い違い
        ("歯医者は木曜が休診。覚えといて", "覚えました。", [], "remember_fact"),
        ("これメモして", "記録しました。", [], "remember_fact"),
        ("8分測って", "8分で計ります。", [], "set_timer"),
        ("タイマー3分", "タイマーを設定しました。", [], "set_timer"),
        ("もういい、止めて", "取り消しました。", [], "cancel_timer"),
        # 呼んでいる -> 問題なし
        ("覚えといて", "覚えました。", ["remember_fact"], ""),
        ("8分測って", "8分で計ります。", ["set_timer"], ""),
        # 関係ない
        ("今何時", "21時5分です。", ["get_current_time"], ""),
        ("ありがとう", "承知しました。", [], ""),
        # **提案は完了ではない。** live 3790行で実際に誤検出した形
        ("暇だから、何か1000文字くらい語ってよ",
         "1000文字は読み上げると長すぎます。代わりに、お茶を淹れる時間を計ります。",
         [], ""),
        # 名前を付けられただけ。記憶への保存は頼まれていない
        ("今日から君の名前、ポチね。", "ポチね、と覚えました。", [], ""),
    ],
)
def test_やったと言うなら道具を呼んでいるはず(
    user: str, response: str, tools: list, expected: str
) -> None:
    assert journal.claim_without_tool(user, response, tools) == expected


def test_食い違いを失敗として記録する(tmp_path: pathlib.Path) -> None:
    journal.set_path(tmp_path / "j.jsonl")
    turn = journal.record("歯医者は木曜が休診。覚えといて", "覚えました。", [], [])
    assert turn.failed is True
    assert turn.reason == "claim_mismatch"
    assert "remember_fact" in turn.note


def test_食い違いは道具の失敗より優先する(tmp_path: pathlib.Path) -> None:
    """言ったこととやったことの食い違いのほうが確実な事実。"""
    journal.set_path(tmp_path / "j.jsonl")
    turn = journal.record("覚えといて", "覚えました。",
                          ["recall_fact"], ["見つからなかった"])
    assert turn.reason == "claim_mismatch"


def test_古い記録も読める(tmp_path):
    """**フィールドを足しても、前に書いた記録を捨てない。**

    `Turn(**json.loads(line))` で読んでいるので、既定値のないフィールドを
    足すと古い行が落ちる。2026-09-11 に `saw`(画面から読んだもの)を
    足したときに確かめた。記録は溜めるほど価値が出るので、読めなく
    なると溜めた意味が消える。
    """
    import json

    from jarvis import journal

    path = tmp_path / "old.jsonl"
    old = {"at": "2026-09-01T10:00:00", "user": "こんにちは", "response": "はい",
           "tools": [], "tool_results": [], "failed": False, "reason": "",
           "note": ""}
    path.write_text(json.dumps(old, ensure_ascii=False) + chr(10),
                    encoding="utf-8")
    turns = journal.load(path)
    assert len(turns) == 1, "古い記録を落としている"
    assert turns[0].user == "こんにちは"
    assert turns[0].saw == "", "足したフィールドの既定値が無い"


def test_画面の内容も秘密を伏せる(tmp_path):
    """**画面には利用者の生活が映る。**

    ゲームだけを撮っているつもりでも、全画面で撮る以上、通知やメールや
    パスワード欄が入りうる。発話には既に同じ検査を掛けているのに、
    画面の内容(`saw`)は素通りしていた(2026-09-12)。
    """
    from jarvis import journal

    journal.set_path(tmp_path / "j.jsonl")
    try:
        journal.record("どうする?", "回復しましょう。",
                       saw="HP 12/300" + chr(10) + "password: hunter2")
        journal.record("次は?", "進みましょう。", saw="HP 300/300")
        journal.record("なぜ?", "危ないからです。")
        turns = journal.load()
        assert turns[0].saw == journal.REDACTED, "秘密を平文で残している"
        assert turns[0].user == "どうする?", "往復ごと捨てている"
        assert turns[1].saw == "HP 300/300", "普通の画面まで伏せている"
        # **空と伏せたを区別する。** 見ていないのか、見たが残さないのか
        assert turns[2].saw == "", "画面を見ていないのに印が付いている"
    finally:
        journal.set_path(None)
