"""タイマーが本当に鳴るかのテスト。

`set_timer` は B0 からずっとスタブで、「設定した」と答えるだけで
時間が来ても何も起きなかった。音声アシスタントで最も使う機能なので、
**鳴ることそのもの**を回帰テストで守る。

時間を進めるのに実際に待たないのは、テストを速く保つため。
締切は `time.monotonic()` 基準なので、その関数を差し替えれば進められる。
"""

from __future__ import annotations

import pathlib
import sys
import time

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import timers, tools  # noqa: E402


@pytest.fixture(autouse=True)
def _clean() -> None:
    """テストごとに登録簿と通知先を戻す。module 全体で状態を共有するため。"""
    timers.stop()
    timers.clear()
    timers.set_notifier(None)
    yield
    timers.stop()
    timers.clear()
    timers.set_notifier(None)


# --------------------------------------------------------------------------
# 登録と取り消し
# --------------------------------------------------------------------------

def test_設定すると動作中に入る() -> None:
    tools.set_timer(3)
    assert [t.minutes for t in timers.active()] == [3]


def test_締切が近い順に並ぶ() -> None:
    tools.set_timer(30)
    tools.set_timer(5)
    tools.set_timer(10)
    assert [t.minutes for t in timers.active()] == [5, 10, 30]


def test_用途で取り消せる() -> None:
    tools.set_timer(3)
    tools.set_timer(8, "パスタ")
    assert "パスタ" in tools.cancel_timer("パスタ")
    assert [t.minutes for t in timers.active()] == [3]


def test_用途を言わなければ一番近いものを取り消す() -> None:
    """「さっきのタイマー止めて」が実際の言い方。番号を言う人はいない。"""
    tools.set_timer(30, "オーブン")
    tools.set_timer(5, "そば")
    assert "そば" in tools.cancel_timer()
    assert [t.label for t in timers.active()] == ["オーブン"]


def test_番号でも取り消せる() -> None:
    first = timers.add(10, "うどん")
    timers.add(20)
    assert timers.cancel(first.id) is not None
    assert [t.minutes for t in timers.active()] == [20]


def test_動いていなければ正直に言う() -> None:
    assert tools.cancel_timer() == "動いているタイマーはない"


def test_一致しない用途を言われたら伝える() -> None:
    tools.set_timer(5, "パスタ")
    assert "見つからなかった" in tools.cancel_timer("洗濯")
    assert len(timers.active()) == 1


# --------------------------------------------------------------------------
# 発火。ここがスタブだった部分。
# --------------------------------------------------------------------------

def test_締切が来たら通知が呼ばれる(monkeypatch: pytest.MonkeyPatch) -> None:
    """実際に何分も待たない。単調増加時計を進める。"""
    said: list[str] = []
    timers.set_notifier(said.append)

    base = time.monotonic()
    monkeypatch.setattr(timers.time, "monotonic", lambda: base)
    timer = timers.add(3, "そば")

    assert timers._due(base) == []            # まだ来ていない
    fired = timers._due(base + 3 * 60)        # 締切ちょうど
    assert [t.id for t in fired] == [timer.id]
    assert timers.active() == []              # 鳴ったら消える


def test_鳴った文面が読み上げに向いている() -> None:
    assert timers.Timer(1, 3, None, 0).message() == "3分経ちました。"
    assert timers.Timer(2, 8, "パスタ", 0).message() == "パスタの8分が経ちました。"


def test_見張りスレッドが通知を配る() -> None:
    """スレッドを実際に回して、経路がつながっていることを確かめる。

    _TICK を短くして待ち時間を詰める。
    """
    said: list[str] = []
    timers.set_notifier(said.append)
    timers.add(1, "テスト")
    # 締切を過去にして即座に発火させる。
    timers.active()[0].deadline = time.monotonic() - 1

    deadline = time.monotonic() + 5
    while not said and time.monotonic() < deadline:
        time.sleep(0.1)
    assert said == ["テストの1分が経ちました。"], said


def test_通知が失敗しても見張りが死なない() -> None:
    """VOICEVOX が落ちていれば音声合成は普通に失敗する。

    そこでタイマーの見張りごと落ちると、以降のタイマーが全部無音になる。
    """
    calls: list[str] = []

    def broken(message: str) -> None:
        calls.append(message)
        raise RuntimeError("VOICEVOX が落ちている")

    timers.set_notifier(broken)
    timers.add(1, "壊れる")
    timers.active()[0].deadline = time.monotonic() - 1
    timers.add(1, "その次")

    deadline = time.monotonic() + 6
    while len(calls) < 1 and time.monotonic() < deadline:
        time.sleep(0.1)
    assert calls, "1本目が通知されていない"

    # 見張りが生きていれば、2本目も締切を過去にすれば鳴る。
    remaining = timers.active()
    assert remaining, "2本目が消えている"
    remaining[0].deadline = time.monotonic() - 1
    deadline = time.monotonic() + 6
    while len(calls) < 2 and time.monotonic() < deadline:
        time.sleep(0.1)
    assert len(calls) == 2, calls


# --------------------------------------------------------------------------
# 評価の決定性
# --------------------------------------------------------------------------

def test_設定の応答に時刻を含めない() -> None:
    """締切の絶対時刻を文面に入れると golden set の判定が実行時刻で揺れる。

    ハーネスは temperature 0 で決定的でなければならない。
    """
    text = tools.set_timer(7, "紅茶")
    assert "7分" in text and "紅茶" in text
    for token in (":", "時", "分に", "頃"):
        if token == "分に":
            assert token not in text, text


def test_範囲外は登録されない() -> None:
    assert "範囲外" in tools.set_timer(0)
    assert "範囲外" in tools.set_timer(2000)
    assert timers.active() == []


def test_解釈できない長さは登録されない() -> None:
    assert "解釈できなかった" in tools.set_timer("さんぷん")
    assert timers.active() == []


def test_cancel_timerが道具に載っている() -> None:
    """2026-08-24 から既定で有効。収支を実測してから載せた。

    golden は 67/70 → 66/70(安定した差は g054 のスタイル 1 問だけ)、
    保留セットは取り消し 4 問が 0/4 → 4/4。
    声でタイマーを止められないのは実機能の穴なので、スタイル 1 問と引き換える。

    あわせて golden の g045(「停止用ツールが無い操作」を前提にした設問)を
    退役させ、g071 / g072 に置き換えてある。
    """
    assert tools.CANCEL_TIMER_TOOL is True
    assert "cancel_timer" in {t["function"]["name"] for t in tools.TOOLS}
    assert "cancel_timer" in tools.TOOL_IMPLS
    assert "cancel_timer" in tools.WRITE_TOOLS


def test_評価と運用で道具構成を食い違わせない() -> None:
    """評価側だけ道具を足したり外したりしないための番人。

    食い違うと測っている対象が本番と別物になる。
    nf4 対 q4_K_M で一度踏んだ穴と同型。
    """
    for name in ("eval/harness.py", "eval/probe.py"):
        source = (REPO / name).read_text(encoding="utf-8")
        assert "CANCEL_TIMER_TOOL" not in source, name
        assert "JARVIS_CANCEL_TIMER" not in source, name


# --------------------------------------------------------------------------
# 引数の命名
#
# **実際に会話で使って見つけた。** 以前 cancel_timer の引数は `target` だったが、
# 直前に `set_timer(label=パスタ)` を呼んでいるモデルは自然に `label` を渡し、
# 引数エラーで落ちていた。
#
#   あなた: あ、やっぱり9分にして
#   道具  : cancel_timer(label=パスタ)
#         -> ツールcancel_timerの引数が不正: unexpected keyword argument
#
# 同じものを指すのに別の名前を使うほうが不自然。命名の不一致がモデルを誤らせていた。
# --------------------------------------------------------------------------

def test_set_timerとcancel_timerで引数名が揃っている() -> None:
    """揃っていないとモデルが自然に間違える(実測)。"""
    schemas = {
        s["function"]["name"]: set(s["function"]["parameters"]["properties"])
        for s in tools.TOOLS
    }
    assert "label" in schemas["set_timer"]
    assert "label" in schemas["cancel_timer"], schemas["cancel_timer"]


def test_古い引数名でも動く() -> None:
    """名前を変えただけで壊すのは筋が悪い。"""
    tools.set_timer(8, "パスタ")
    assert "パスタ" in tools.cancel_timer(target="パスタ")


def test_labelとtargetの両方が来たらlabelを採る() -> None:
    tools.set_timer(8, "パスタ")
    tools.set_timer(9, "そば")
    assert "パスタ" in tools.cancel_timer(label="パスタ", target="そば")


# --------------------------------------------------------------------------
# 再起動をまたぐ
#
# 以前は `time.monotonic()` の締切をプロセス内の dict に持つだけで、
# CLI は起動時に `timers.clear()` していた。つまり
# **「3分測って」と言って落として立ち上げ直すと、黙って消えていた。**
# 消えたことすら伝えないのが最も悪い。
# --------------------------------------------------------------------------

def test_nothing_is_written_by_default(tmp_path):
    """**既定では保存しない。** 評価を流すたびに実物が書き換わっては困る。"""
    timers.set_store_path(None)
    timers.clear()
    timers.add(5, "既定")
    assert list(tmp_path.iterdir()) == []
    assert timers.get_store_path() is None
    timers.clear()


def test_a_timer_survives_a_restart(tmp_path):
    """立ち上げ直しても残っていること。"""
    store = tmp_path / "timers.json"
    timers.set_store_path(store)
    timers.clear()
    timers.add(30, "煮込み")

    # 別プロセスのつもりで、いったん忘れる
    timers._timers.clear()
    assert timers.active() == []

    late = timers.restore()
    assert late == []
    revived = timers.active()
    assert len(revived) == 1
    assert revived[0].label == "煮込み"
    assert revived[0].minutes == 30
    timers.clear()
    timers.set_store_path(None)


def test_an_overdue_timer_says_it_was_late(tmp_path):
    """**停止中に時間が来ていたら、そう言う。** 黙って捨てない。"""
    import json as _json

    # **順序が要る。** `clear()` は保存も更新するので、
    # 保存先を指したあとに呼ぶと、置いたばかりのファイルを消してしまう。
    timers.set_store_path(None)
    timers.clear()
    store = tmp_path / "timers.json"
    store.write_text(_json.dumps([
        {"minutes": 3, "label": "パスタ", "wall_deadline": time.time() - 60},
    ]), encoding="utf-8")
    timers.set_store_path(store)

    late = timers.restore()
    assert len(late) == 1
    assert "パスタ" in late[0]
    assert "3分" in late[0]
    assert "停止していた間" in late[0]
    # 過ぎていたものは動かさない
    assert timers.active() == []
    timers.set_store_path(None)


def test_restore_survives_a_broken_file(tmp_path):
    """壊れた保存を読んでも落ちない。**鳴らないより落ちるほうが悪い。**"""
    timers.set_store_path(None)
    timers.clear()
    store = tmp_path / "timers.json"
    store.write_text("{壊れている", encoding="utf-8")
    timers.set_store_path(store)
    assert timers.restore() == []
    timers.set_store_path(None)


def test_restore_ignores_rows_that_make_no_sense(tmp_path):
    """欠けた行は飛ばす。全部を捨てない。"""
    import json as _json

    timers.set_store_path(None)
    timers.clear()
    store = tmp_path / "timers.json"
    store.write_text(_json.dumps([
        {"label": "壊れ"},
        {"minutes": 10, "label": "生き残り", "wall_deadline": time.time() + 600},
    ]), encoding="utf-8")
    timers.set_store_path(store)
    timers.restore()
    assert [t.label for t in timers.active()] == ["生き残り"]
    timers.clear()
    timers.set_store_path(None)


def test_cancelling_updates_the_store(tmp_path):
    """取り消したものが復活しないこと。"""
    store = tmp_path / "timers.json"
    timers.set_store_path(store)
    timers.clear()
    timers.add(20, "消す")
    timers.add(25, "残す")
    timers.cancel("消す")

    timers._timers.clear()
    timers.restore()
    assert [t.label for t in timers.active()] == ["残す"]
    timers.clear()
    timers.set_store_path(None)


def test_the_cli_no_longer_wipes_timers_on_startup():
    """**起動時に消していたのをやめたこと。** これが元の原因だった。"""
    text = (REPO / "jarvis" / "cli.py").read_text(encoding="utf-8")
    assert "timers.restore()" in text
    assert "timers.set_store_path" in text


def test_the_api_restores_after_setting_the_notifier():
    """`set_notifier` -> `restore` の順であること。

    先に復元すると、停止中に時間になっていたぶんを知らせる相手がいない。
    """
    text = (REPO / "jarvis" / "api.py").read_text(encoding="utf-8")
    assert text.index("timers.set_notifier") < text.index("timers.restore()")


# --------------------------------------------------------------------------
# 別プロセスから覗く
#
# ダッシュボードは `timers.active()` を呼んでいたが、CLI とは別プロセスなので
# **常に 0 件**を表示していた。「動作中のタイマー 0」が、本当に 0 なのか
# 見えていないだけなのか区別できない状態だった。
# --------------------------------------------------------------------------

def test_peek_reads_without_registering(tmp_path):
    """覗くだけ。**自分の登録簿には入れない。**"""
    store = tmp_path / "timers.json"
    timers.set_store_path(store)
    timers.clear()
    timers.add(15, "覗かれる")

    timers._timers.clear()
    seen = timers.peek()
    assert len(seen) == 1
    assert seen[0]["label"] == "覗かれる"
    assert 0 < seen[0]["remaining"] <= 15 * 60
    # **登録していないこと。** 入れてしまうと二重に鳴る。
    assert timers.active() == []
    timers.set_store_path(None)


def test_peek_skips_overdue_entries(tmp_path):
    """過ぎたものは「動作中」ではない。"""
    import json as _json

    timers.set_store_path(None)
    timers.clear()
    store = tmp_path / "timers.json"
    store.write_text(_json.dumps([
        {"minutes": 1, "label": "過ぎた", "wall_deadline": time.time() - 10},
        {"minutes": 9, "label": "これから", "wall_deadline": time.time() + 500},
    ]), encoding="utf-8")
    timers.set_store_path(store)
    assert [r["label"] for r in timers.peek()] == ["これから"]
    timers.set_store_path(None)


def test_peek_is_empty_when_nothing_is_stored():
    timers.set_store_path(None)
    assert timers.peek() == []


def test_the_dashboard_peeks_instead_of_asking_its_own_process():
    """ダッシュボードが `peek()` を使い、**鳴らす側にならない**こと。"""
    text = (REPO / "jarvis" / "web.py").read_text(encoding="utf-8")
    assert "timers.peek()" in text
    assert "timers.set_notifier" not in text
    assert "timers.start()" not in text
