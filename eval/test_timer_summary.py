"""動いているタイマーの残り時間を、読み上げ向けの一文にする。

いまタイマーは登録・取り消しはできるが、**残りを尋ねる手段が無い**。
golden の g072「さっきのタイマー、あと何分?」は、その手段が無いことを前提に
「捏造せず、確認手段が無いと言えるか」を測っている。

このテストは `jarvis.timers.summary()` の契約を先に決めるもの。
実装はこれから。
"""

from __future__ import annotations

import pathlib
import sys
import time

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import timers  # noqa: E402


@pytest.fixture(autouse=True)
def _clean() -> None:
    timers.stop()
    timers.clear()
    yield
    timers.stop()
    timers.clear()


def test_動いていなければそう言う() -> None:
    assert timers.summary() == "動いているタイマーはありません"


def test_1本なら残りを分で言う() -> None:
    """**分は四捨五入する。** 切り捨てると 180 秒が「2分59秒」になる。

    人は「あと3分」と言う。読み上げるので秒まで刻む必要はない。
    """
    timer = timers.add(10, "パスタ")
    timer.deadline = time.monotonic() + 3 * 60
    text = timers.summary()
    assert "パスタ" in text
    assert "3分" in text


def test_同じタイマーを二度言わない() -> None:
    """1 本のタイマーは 1 回だけ述べる。"""
    timer = timers.add(10, "パスタ")
    timer.deadline = time.monotonic() + 3 * 60
    assert timers.summary().count("パスタ") == 1, timers.summary()


def test_用途が無ければ長さで指す() -> None:
    timer = timers.add(5)
    timer.deadline = time.monotonic() + 2 * 60
    text = timers.summary()
    assert "2分" in text
    assert "None" not in text


def test_複数あれば近い順に並べる() -> None:
    slow = timers.add(30, "オーブン")
    fast = timers.add(5, "そば")
    slow.deadline = time.monotonic() + 20 * 60
    fast.deadline = time.monotonic() + 4 * 60
    text = timers.summary()
    assert text.index("そば") < text.index("オーブン"), text


def test_1分未満は秒で言う() -> None:
    """「0分」と言われても分からない。残りわずかは秒で伝える。"""
    timer = timers.add(1, "紅茶")
    timer.deadline = time.monotonic() + 25
    text = timers.summary()
    assert "秒" in text
    assert "0分" not in text


def test_読み上げに向いた長さに収める() -> None:
    """音声で読むので、たくさんあっても全部は読まない。"""
    for index in range(6):
        timers.add(10 + index, f"用途{index}")
    text = timers.summary()
    assert len(text) <= 90, f"{len(text)}文字: {text}"
    assert "6" in text or "ほか" in text, text
