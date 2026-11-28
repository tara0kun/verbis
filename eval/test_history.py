"""会話履歴に道具のやり取りを残すことのテスト。

なぜ要るか
----------
**実使用で見つけた失敗の真因がここだった。**

    1件目「燃えるゴミは火曜と金曜。覚えといて」 -> remember_fact  ok
    2件目「歯医者は木曜が休診。覚えといて」     -> 道具なし。「覚えました。」

保存していないのに覚えたと答える。当初これをモデルの欠陥だと考えたが、
**切り分けたら CLI の欠陥だった。**

`chat_with_tools` は `list(messages)` でコピーするので、道具のやり取りは
呼び出し側の履歴に残らない。`run_turn` が最終応答だけを積んでいたため、
モデルが 2 ターン目に見る履歴はこうなっていた。

    user:      燃えるゴミは火曜と金曜。覚えといて
    assistant: 覚えました。          <- 道具を呼んだ痕跡が無い
    user:      歯医者は木曜が休診。覚えといて

**自分が道具を呼んだ証拠が消えているので、「記憶を頼まれたら文だけ返す」
という自分の前例を真似する。** 4 件続けて覚えさせたときの実測:

    最終応答だけ残す  v11 2/8   v2 4/8
    道具ごと残す      v11 8/8   v2 8/8

言い回し(「これも覚えて」等)は無関係で、単独で頼めば両モデルとも必ず呼ぶ。
**順番だけが効いていた。**

ここでは模型を立てずに、`run_turn` が履歴をどう組むかだけを見る。
実モデルでの 4/4 は `eval/e2e_smoke.py` と手動確認で押さえてある。
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import cli  # noqa: E402


def fake_response(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """道具を 1 つ呼んだときの `chat_with_tools` の戻り値を模す。"""
    return {
        "content": "覚えました。",
        "messages": [
            *messages,
            {"role": "assistant", "tool_calls": [
                {"function": {"name": "remember_fact",
                              "arguments": {"fact": "燃えるゴミは火曜と金曜"}}}
            ]},
            {"role": "tool", "tool_name": "remember_fact",
             "content": "記憶した: 燃えるゴミは火曜と金曜"},
        ],
        "tool_calls": [{"name": "remember_fact", "arguments": {}, "result": "記憶した"}],
        "rounds": 2,
    }


@pytest.fixture()
def no_voice(monkeypatch: pytest.MonkeyPatch):
    """TTS を黙らせる。"""
    monkeypatch.setattr(cli.tts, "speak", lambda *a, **k: None, raising=False)


def test_道具のやり取りが履歴に残る(monkeypatch: pytest.MonkeyPatch, no_voice) -> None:
    """**これが本題。** 残らないと、次のターンでモデルが道具を呼ばなくなる。"""
    monkeypatch.setattr(cli.llm, "chat_with_tools",
                        lambda model, messages, **kw: fake_response(messages))
    history = cli._fresh_history()
    cli.run_turn(history, "燃えるゴミは火曜と金曜。覚えといて",
                 model="dummy", voice=False, speaker=0, show_timing=False)

    roles = [m.get("role") for m in history]
    assert "tool" in roles, f"道具の結果が履歴に残っていない: {roles}"
    assert any(m.get("tool_calls") for m in history), "道具の呼び出しが残っていない"
    assert history[-1] == {"role": "assistant", "content": "覚えました。"}


def test_最終応答も残る(monkeypatch: pytest.MonkeyPatch, no_voice) -> None:
    """道具を残すあまり本文を落とすと「さっき何の話」に答えられなくなる。"""
    monkeypatch.setattr(cli.llm, "chat_with_tools",
                        lambda model, messages, **kw: fake_response(messages))
    history = cli._fresh_history()
    cli.run_turn(history, "覚えといて", model="dummy", voice=False,
                 speaker=0, show_timing=False)
    texts = [m.get("content") for m in history if m.get("role") == "assistant"]
    assert "覚えました。" in texts


def test_道具を呼ばないターンでも壊れない(monkeypatch: pytest.MonkeyPatch, no_voice) -> None:
    monkeypatch.setattr(
        cli.llm, "chat_with_tools",
        lambda model, messages, **kw: {"content": "おはようございます。",
                                       "messages": list(messages), "tool_calls": []},
    )
    history = cli._fresh_history()
    cli.run_turn(history, "おはよう", model="dummy", voice=False,
                 speaker=0, show_timing=False)
    assert history[0]["role"] == "system"
    assert history[-1] == {"role": "assistant", "content": "おはようございます。"}


# --------------------------------------------------------------------------
# 刈り込み
#
# 道具のやり取りを残すぶん履歴が伸びる。num_ctx は 4096 で、system と道具
# スキーマだけで約 2100 トークン使うので、放っておくと溢れる。
# --------------------------------------------------------------------------

def test_上限を超えたら頭から捨てる() -> None:
    history = [{"role": "system", "content": "S"}]
    history += [{"role": "user", "content": f"u{i}"} for i in range(60)]
    cli._trim_history(history)
    assert len(history) - 1 <= cli.MAX_HISTORY_MESSAGES
    assert history[0]["content"] == "S", "system を捨ててはいけない"
    assert history[-1]["content"] == "u59", "新しいほうを残す"


def test_宙ぶらりんのtoolを先頭に残さない() -> None:
    """対応する assistant の tool_calls が無い tool メッセージは不正。

    頭から機械的に捨てると、道具の結果だけが先頭に取り残されうる。
    """
    history = [{"role": "system", "content": "S"}]
    for i in range(20):
        history.append({"role": "user", "content": f"u{i}"})
        history.append({"role": "assistant", "tool_calls": [{"function": {"name": "x"}}]})
        history.append({"role": "tool", "tool_name": "x", "content": f"r{i}"})
    cli._trim_history(history)
    assert history[1].get("role") != "tool", "宙ぶらりんの tool が先頭に残っている"


def test_長い道具の結果は切り詰める() -> None:
    """web_search だけが長くなりうる。結果はその場で要約済みなので全文は不要。"""
    history = [
        {"role": "system", "content": "S"},
        {"role": "tool", "tool_name": "web_search", "content": "あ" * 5000},
    ]
    cli._trim_history(history)
    assert len(history[1]["content"]) <= cli.MAX_TOOL_RESULT_CHARS + 1


def test_短い結果はそのまま() -> None:
    """実測では道具の結果は 11〜22 文字。切り詰めが誤爆しないこと。"""
    history = [
        {"role": "system", "content": "S"},
        {"role": "tool", "tool_name": "remember_fact", "content": "記憶した: ゴミは火曜"},
    ]
    cli._trim_history(history)
    assert history[1]["content"] == "記憶した: ゴミは火曜"
