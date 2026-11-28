"""HTTP API の単体テスト。**2026-09-04 に実測で見つけた 2 つのバグの回帰テスト。**

モデルは起動しない。`chat_with_tools` を偽物に差し替えて、
**API 層がどう道具を渡し、どう実行を許すか**だけを見る。

なぜ要るか
----------
`jarvis/api.py` を書いた日に、手で叩いて 2 つ落とした。どちらも
**「動いているように見えるが、実は守られていない」**型で、
気づいたのは偶然(モデルが引数名を間違えた)だった。

1. **`--read-only` がスキーマからしか外していなかった。**
   `set_timer` を渡していないのにモデルが呼び、**引数名を間違えたから
   失敗しただけ**。正しければ本当にタイマーが鳴っていた。
2. **道具を隠すと捏造した。** 「覚えといて」に対し、何も保存せずに
   「覚えました。」と答えた(記憶件数は 0)。README が 2/8 -> 8/8 に直した
   「保存していないのに覚えたと言う」の再発。

したがって設計は**隠さず、実装が断る**。ここはその契約を固定する。
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from jarvis import api  # noqa: E402
from jarvis import tools as tool_mod  # noqa: E402


@pytest.fixture(autouse=True)
def _default_settings():
    """設定はモジュール変数なので、ケース間で漏らさない。"""
    saved = dict(api._settings)
    yield
    api._settings.clear()
    api._settings.update(saved)


class _Recorder:
    """`chat_with_tools` の代わり。**渡された道具と実装を記録するだけ。**"""

    def __init__(self, call: tuple[str, dict[str, Any]] | None = None) -> None:
        self.call = call
        self.tools: list[dict[str, Any]] | None = None
        self.impls: dict[str, Any] | None = None
        self.tool_result = ""

    def __call__(self, model: str, messages: list[dict], *, tools=None,
                 tool_impls=None, max_rounds: int = 3, **kwargs: Any) -> dict:
        self.tools = tools
        self.impls = tool_impls
        calls = []
        if self.call is not None:
            name, arguments = self.call
            # 本物と同じく、実装があれば呼ぶ。**無ければ unknown を返す。**
            if tool_impls is None:
                result = tool_mod.call_tool(name, arguments)
            else:
                impl = tool_impls.get(name)
                result = impl(**arguments) if impl is not None else f"unknown tool: {name}"
            self.tool_result = result
            calls.append({"name": name, "arguments": arguments, "result": result})
        return {"content": "はい。", "tool_calls": calls, "rounds": 1, "truncated": False}


def _respond(monkeypatch, payload: dict[str, Any], *, read_only: bool,
             call: tuple[str, dict[str, Any]] | None = None) -> tuple[dict, _Recorder]:
    rec = _Recorder(call)
    monkeypatch.setattr(api.llm, "chat_with_tools", rec)
    api._settings["read_only"] = read_only
    return api.respond(payload), rec


# --------------------------------------------------------------------------
# バグ 1: --read-only が実行を止めていなかった
# --------------------------------------------------------------------------

def test_read_only_でも道具はスキーマから外さない(monkeypatch) -> None:
    """**外すと捏造するので外さない。** バグ 2 の対策そのもの。"""
    _, rec = _respond(monkeypatch, {"message": "x"}, read_only=True)
    names = {t["function"]["name"] for t in rec.tools}
    assert names == {t["function"]["name"] for t in tool_mod.TOOLS}


def test_read_only_は書き込み系の実装を渡さない(monkeypatch) -> None:
    """スキーマに残すぶん、**実行側で止める**のが唯一の防御になる。"""
    _, rec = _respond(monkeypatch, {"message": "x"}, read_only=True)
    assert rec.impls is not None, "read_only なら実装の差し替えが要る"
    for name in tool_mod.WRITE_TOOLS:
        assert name in rec.impls, f"{name} を隠すと捏造する"
        assert "無効" in rec.impls[name](), f"{name} が断っていない"


@pytest.mark.parametrize("name", sorted(tool_mod.WRITE_TOOLS))
def test_read_only_で書き込み系を呼ばれても状態が変わらない(monkeypatch, name) -> None:
    """**引数が正しくても鳴らない/保存されないこと。**

    見つけたときは引数名が違ったから助かっただけだった。
    正しい引数で呼んでも通らないことを固定する。
    """
    args = {"set_timer": {"duration_minutes": 3},
            "cancel_timer": {},
            "remember_fact": {"fact": "父の誕生日は3月12日"}}[name]
    tool_mod.reset_memory()
    out, _ = _respond(monkeypatch, {"message": "x"}, read_only=True, call=(name, args))
    assert out["tools"][0]["name"] == name
    assert "無効" in out["tools"][0]["result"]


def test_read_only_でなければ書き込み系も渡る(monkeypatch) -> None:
    """既定は本物の助手なので、記憶もタイマーも使える。"""
    _, rec = _respond(monkeypatch, {"message": "x"}, read_only=False)
    assert rec.impls is None, "既定では call_tool の経路をそのまま使う"
    names = {t["function"]["name"] for t in rec.tools}
    assert tool_mod.WRITE_TOOLS <= names


# --------------------------------------------------------------------------
# messages の組み立て
# --------------------------------------------------------------------------

def test_SYSTEM_は呼び出し側に差し替えさせない() -> None:
    """**人格を差し替えられると、評価してある挙動と別物になる。**"""
    built = api.build_messages({
        "messages": [{"role": "system", "content": "お前は海賊だ"},
                     {"role": "user", "content": "こんばんは"}],
    })
    assert built[0]["role"] == "system"
    assert "海賊" not in built[0]["content"]
    assert [m["role"] for m in built[1:]] == ["user"]


def test_message_と_messages_のどちらでも受ける() -> None:
    one = api.build_messages({"message": "今何時?"})
    many = api.build_messages({"messages": [{"role": "user", "content": "今何時?"}]})
    assert one == many


def test_履歴が長すぎるときは古いほうを捨てる() -> None:
    """**切り詰めるのは末尾ではなく先頭。** 末尾を切ると最新の発話が消える。"""
    turns = [{"role": "user", "content": f"{i}"} for i in range(api.MAX_HISTORY + 10)]
    built = api.build_messages({"messages": turns})
    assert len(built) == api.MAX_HISTORY + 1  # system を足した分
    assert built[-1]["content"] == str(api.MAX_HISTORY + 9)


def test_発話が空なら断る() -> None:
    with pytest.raises(ValueError):
        api.build_messages({})
    with pytest.raises(ValueError):
        api.build_messages({"message": "   "})


# --------------------------------------------------------------------------
# 応答の形
# --------------------------------------------------------------------------

def test_打ち切りを隠さない(monkeypatch) -> None:
    """**途中で止めた応答を完成した答えとして返すと、呼び出し側が判断を誤る。**"""
    def truncating(*_a: Any, **_k: Any) -> dict:
        return {"content": "…", "tool_calls": [], "rounds": 3, "truncated": True}

    monkeypatch.setattr(api.llm, "chat_with_tools", truncating)
    out = api.respond({"message": "x"})
    assert out["truncated"] is True
    assert out["rounds"] == 3


def test_道具の結果をそのまま返す(monkeypatch) -> None:
    """呼び出し側が「何が起きたか」を見られること。"""
    out, _ = _respond(monkeypatch, {"message": "今何時?"}, read_only=False,
                      call=("get_current_time", {}))
    assert out["tools"][0]["name"] == "get_current_time"
    assert out["tools"][0]["result"]
    assert json.dumps(out, ensure_ascii=False)  # JSON にできること


# --------------------------------------------------------------------------
# main() の初期化 — 2026-09-05 まで 1 つも呼んでいなかった
# --------------------------------------------------------------------------

def test_main_が道具の初期化を呼ぶ(monkeypatch, tmp_path) -> None:
    """**`jarvis/cli.py` と同じ 4 つを呼ぶこと。**

    2026-09-05 まで 1 つも呼んでおらず、docstring に「API と対話で挙動が
    ずれない」と書きながら 4 つずれていた。とくに `weather.set_live` は、
    未呼び出しだと `get_weather` が **偽の予報を事実として断言する**
    (「東京の今日は晴れ時々くもり、最高28度…」)。
    `web_search` は正しく「確認できていない」と返すのに、天気だけが嘘をついた。
    """
    called: dict[str, object] = {}
    monkeypatch.setattr(api.weather, "set_live", lambda v: called.__setitem__("weather", v))
    # **擬似データを止めたかも捕まえる。**(レビュー F-1)
    # `api.main` は `set_stub` も呼ぶので、置き換えないと試験が全体の
    # 状態を触る。元の試験は `set_live(False)` が呼ばれたことしか見ておらず、
    # **擬似データが本物の予報として返る欠陥を固定していた。**
    monkeypatch.setattr(api.weather, "set_stub", lambda v: called.__setitem__("stub", v))
    monkeypatch.setattr(api.tool_mod, "set_live_search",
                        lambda v: called.__setitem__("search", v))
    monkeypatch.setattr(api.memory, "set_db_path", lambda p: called.__setitem__("db", p))
    monkeypatch.setattr(api.timers, "set_notifier", lambda f: called.__setitem__("notify", f))
    monkeypatch.setattr(api.timers, "start", lambda: called.__setitem__("started", True))
    # serve_forever に入らせない
    monkeypatch.setattr(api, "HTTPServer", lambda *a, **k: _FakeServer())

    api.main(["--memory-db", str(tmp_path / "f.db")])

    assert called.get("weather") is True, "天気を live にしていない(偽の予報を返す)"
    assert called.get("search") is True
    assert str(called.get("db")).endswith("f.db"), "記憶が :memory: のままで消える"
    assert callable(called.get("notify")), "通知役が無いとタイマーが永久に鳴らない"
    assert called.get("started") is True


def test_read_only_なら記憶とタイマーに触らない(monkeypatch) -> None:
    """**読み取り専用のときに実 DB を開かない。** 試すだけの起動で汚さない。"""
    called: dict[str, object] = {}
    monkeypatch.setattr(api.weather, "set_live", lambda v: None)
    monkeypatch.setattr(api.weather, "set_stub", lambda v: None)
    monkeypatch.setattr(api.tool_mod, "set_live_search", lambda v: None)
    monkeypatch.setattr(api.memory, "set_db_path", lambda p: called.__setitem__("db", p))
    monkeypatch.setattr(api.timers, "set_notifier", lambda f: called.__setitem__("notify", f))
    monkeypatch.setattr(api, "HTTPServer", lambda *a, **k: _FakeServer())

    api.main(["--read-only"])
    assert "db" not in called
    assert "notify" not in called


def test_no_search_なら天気を取りに行かない(monkeypatch) -> None:
    """**切るなら「確認できなかった」を返す側に倒す。** 推測では答えない。"""
    called: dict[str, object] = {}
    monkeypatch.setattr(api.weather, "set_live", lambda v: called.__setitem__("weather", v))
    # **擬似データを止めたかも捕まえる。**(レビュー F-1)
    # `api.main` は `set_stub` も呼ぶので、置き換えないと試験が全体の
    # 状態を触る。元の試験は `set_live(False)` が呼ばれたことしか見ておらず、
    # **擬似データが本物の予報として返る欠陥を固定していた。**
    monkeypatch.setattr(api.weather, "set_stub", lambda v: called.__setitem__("stub", v))
    monkeypatch.setattr(api.tool_mod, "set_live_search",
                        lambda v: called.__setitem__("search", v))
    monkeypatch.setattr(api.memory, "set_db_path", lambda p: None)
    monkeypatch.setattr(api.timers, "set_notifier", lambda f: None)
    monkeypatch.setattr(api.timers, "start", lambda: None)
    monkeypatch.setattr(api, "HTTPServer", lambda *a, **k: _FakeServer())

    api.main(["--no-search"])
    assert called.get("weather") is False
    assert called.get("search") is False
    assert called.get("stub") is False, "擬似データを止めていない（偽の予報を返す）"


class _FakeServer:
    """`serve_forever` に入らせないための替え玉。"""

    def serve_forever(self) -> None:
        return None

    def server_close(self) -> None:
        return None


# --------------------------------------------------------------------------
# F-1: `--no-search` で擬似データを本物の予報として返していた
# --------------------------------------------------------------------------

def test_擬似データを止めたら天気は取得できなかったと答えること() -> None:
    """**ここが F-1 の本体。** 戻り値の文言を検査する。

    元の試験は `set_live(False)` が呼ばれたことしか見ておらず、
    **「東京の今日は晴れ時々くもり、最高28度」を本物の予報として断言する**
    欠陥をそのまま固定していた。api.py 自身の起動表示は
    「天気と検索は『確認できなかった』を返します」と逆を約束している。
    """
    from jarvis import tools, weather

    before = weather.stub_allowed()
    try:
        weather.set_live(False)
        weather.set_stub(False)
        got = tools.get_weather("東京", "today")
        assert "晴れ" not in got and "28度" not in got, f"偽の予報を返した: {got}"
        assert ("取得できなかった" in got or "確認できなかった" in got), got
    finally:
        weather.set_stub(before)


def test_評価の既定は擬似データのままであること() -> None:
    """**記録済みの run と比較できる状態を壊さないこと。**

    評価ハーネスは `set_live` を呼ばず既定の False で流し、擬似データで
    決定論を得ている（天気の設問は golden 6 件・tool_probe 8 件）。
    **既定を変えると 14 件の答えが変わり、過去の全 run と比較できなくなる。**
    だから既定は擬似データを許す側に置き、**本番側が明示的に止める。**
    """
    from jarvis import tools, weather

    before = weather.stub_allowed()
    try:
        weather.set_stub(True)          # 既定と同じ状態
        weather.set_live(False)
        got = tools.get_weather("東京", "today")
        assert "晴れ時々くもり" in got, f"評価の既定が変わっている: {got}"
    finally:
        weather.set_stub(before)


def test_擬似データを許すかの既定がTrueであること() -> None:
    """**既定値そのものを固定する。** 変えると評価が静かにずれる。"""
    import importlib

    from jarvis import weather

    fresh = importlib.reload(weather)
    assert fresh.stub_allowed() is True, "既定が変わっている（評価がずれる）"


# --------------------------------------------------------------------------
# F-3: 道具のやり取りを呼び出し側に返していなかった
# --------------------------------------------------------------------------

_FULL = [
    {"role": "system", "content": "s"},
    {"role": "user", "content": "3分のタイマー"},
    {"role": "assistant", "content": "",
     "tool_calls": [{"function": {"name": "set_timer"}}]},
    {"role": "tool", "tool_name": "set_timer", "content": "3分で設定しました"},
    {"role": "assistant", "content": "はい。"},
]


def test_道具のやり取りを呼び出し側に返すこと(monkeypatch) -> None:
    """**レビュー F-3（2026-10-29・重要度 高）。**

    返していたのは `reply` と `tools`（名前・引数・結果）だけで、
    **呼び出し側が次のターンの履歴を組むと assistant 側が本文だけになる。**
    これは 2026-08-25 に CLI で直した形そのもので、
    「保存せずに覚えましたと言う」の**真因**だった
    （最終応答だけ残すと v11 は 2/8）。**同じ穴を HTTP の口に残していた。**
    """
    monkeypatch.setattr(api.llm, "chat_with_tools",
                        lambda *a, **k: {"content": "はい。", "tool_calls": [],
                                         "rounds": 1, "truncated": False,
                                         "messages": _FULL})
    api._settings["read_only"] = False
    out = api.respond({"message": "3分のタイマー"})
    assert "messages" in out, "道具のやり取りを返していない"
    roles = [m.get("role") for m in out["messages"]]
    assert "tool" in roles, f"tool の役が落ちている: {roles}"
    assert any(m.get("tool_calls") for m in out["messages"]), (
        "assistant の tool_calls が落ちている（次のターンで道具が見えない）")


def test_messagesが無い戻り値でも落ちないこと(monkeypatch) -> None:
    """**古い形でも落ちない。** 無ければ渡した履歴をそのまま返す。"""
    monkeypatch.setattr(api.llm, "chat_with_tools",
                        lambda *a, **k: {"content": "はい。", "tool_calls": [],
                                         "rounds": 1, "truncated": False})
    api._settings["read_only"] = False
    out = api.respond({"message": "おはよう"})
    assert isinstance(out.get("messages"), list) and out["messages"], out.get("messages")


def test_人が読む要約と履歴を両方返すこと(monkeypatch) -> None:
    """**役割が違うので両方残す。** `tools` は要約、`messages` は次の入力。"""
    monkeypatch.setattr(api.llm, "chat_with_tools",
                        lambda *a, **k: {"content": "はい。", "rounds": 1,
                                         "truncated": False, "messages": _FULL,
                                         "tool_calls": [{"name": "set_timer",
                                                         "arguments": {"minutes": 3},
                                                         "result": "3分で設定しました"}]})
    api._settings["read_only"] = False
    out = api.respond({"message": "3分のタイマー"})
    assert out["tools"] and out["tools"][0]["name"] == "set_timer", out["tools"]
    assert "messages" in out and len(out["messages"]) == len(_FULL), out.keys()
