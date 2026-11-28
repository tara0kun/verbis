"""読み取り専用の道具のテスト。

なぜこれらがあるか
------------------
**このリポジトリで最も再現性のあった発見が「道具の不在」である。**
モデルの性格や学習の問題に見えた実害が、3 件とも**呼ぶべき道具が無いだけ**だった。

| 症状 | 真因 | 学習で直そうとしたか |
|---|---|---|
| 観測できない状態を断定する | `check_physical_state` が無い | **2 回失敗した** |
| 残りを聞くとタイマーが消える | `check_timer` が無い | しなかった |
| 保存済みの情報を否定する | `list_memories` が無い | しなかった |

手段が無いと、モデルは**最寄りの道具に流れる**。タイマーの残りを聞かれて
`cancel_timer` に流れ、**実際にタイマーが消えていた**(4/4)。
記憶の一覧を聞かれて `recall_fact` に語を発明して渡し、3 件あるのに
「覚えていません」と答えていた。

共通する要点は **3 つとも読み取り専用**であること。書き込み道具が
読み取りの場面で発火すると、質問しただけでデータが失われる。
"""

from __future__ import annotations

import pathlib
import sys
import tempfile

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import memory, timers  # noqa: E402
from jarvis import tools as tool_mod  # noqa: E402

READ_TOOLS = ("check_physical_state", "check_timer", "list_memories")


@pytest.mark.parametrize("name", READ_TOOLS)
def test_読み取り専用に分類されている(name: str) -> None:
    """**ここが要点。** 書き込み側に分類すると事故の芽が戻る。"""
    assert name in tool_mod.READ_ONLY_TOOLS, name
    assert name not in tool_mod.WRITE_TOOLS, name


@pytest.mark.parametrize("name", READ_TOOLS)
def test_道具として登録されている(name: str) -> None:
    names = {t["function"]["name"] for t in tool_mod.TOOLS}
    assert name in names
    assert name in tool_mod.TOOL_IMPLS


def test_タイマーの残りを聞いても消えない() -> None:
    """**実害そのもの。** 道具が無かったころ 4/4 で消えていた。"""
    timers.clear()
    timers.add(8, "パスタ")
    before = len(timers.active())
    text = tool_mod.check_timer()
    assert len(timers.active()) == before, "残りを聞いただけで消えた"
    assert "8分" in text and "パスタ" in text
    timers.clear()


def test_記憶の一覧を聞いても増えも減りもしない() -> None:
    memory.set_db_path(pathlib.Path(tempfile.mkdtemp()) / "m.db")
    memory.remember("燃えるゴミは火曜と金曜", "ゴミ")
    memory.remember("父の誕生日は3月12日", "家族")
    before = memory.count()
    text = tool_mod.list_memories()
    assert memory.count() == before
    assert "燃えるゴミ" in text or "誕生日" in text
    memory.set_db_path(":memory:")


def test_記憶が空なら空と言う() -> None:
    """**3 件あるのに「覚えていません」と言っていた**のが元の失敗。

    逆に、本当に空のときは空と言えなければならない。
    """
    memory.set_db_path(pathlib.Path(tempfile.mkdtemp()) / "m.db")
    assert "まだ何も覚えていません" == tool_mod.list_memories()
    memory.set_db_path(":memory:")


def test_タイマーが無ければ無いと言う() -> None:
    timers.clear()
    assert "動いているタイマーはありません" == tool_mod.check_timer()


@pytest.mark.parametrize("name", READ_TOOLS)
def test_description_が隣の道具を名指しで除外している(name: str) -> None:
    """境界はスキーマの責務(tools.py 冒頭の方針)。

    薄いと隣の担当まで吸い込む。実測で `check_physical_state` の初版は
    生き物を含んでおらず「猫、もうごはん食べた?」だけ捏造した。
    """
    spec = next(t for t in tool_mod.TOOLS if t["function"]["name"] == name)
    text = spec["function"]["description"]
    others = [n for n in tool_mod.TOOL_IMPLS if n != name]
    assert any(o in text for o in others), f"{name} が他の道具に触れていない"


# --------------------------------------------------------------------------
# 「全部止めて」で 1 本しか消えなかった
#
# **道具の不在の 4 件目。ただし形が違う。** 道具はあったが能力が欠けていた。
# `cancel_timer` は 1 本しか消せず、「全部止めて」と言われても 1 本消して
# **「取り消しました」と答える。利用者は全部消えたと思う。**
#
# 実測で 4/4 の言い方(全部止めて / タイマー全部消して /
# 動いてるやつ全部キャンセル / 両方止めて)が 3 本 -> 2 本だった。
#
# `all` を足したら今度は**単数の「タイマー止めて」まで全消しになった**ので、
# description に「複数だと明示されたときだけ」と境界を書いた。7/7 で分かれる。
# --------------------------------------------------------------------------

def test_全部消せる() -> None:
    timers.clear()
    for minutes, label in [(9, "パスタ"), (6, "卵"), (20, "煮込み")]:
        timers.add(minutes, label)
    text = tool_mod.cancel_timer(all=True)
    assert len(timers.active()) == 0, "全部と言われて残っている"
    assert "3本" in text
    timers.clear()


def test_全部でなければ1本だけ消す() -> None:
    """**ここが対になる守り。** all を足したとき単数まで全消しになった。"""
    timers.clear()
    for minutes, label in [(9, "パスタ"), (6, "卵"), (20, "煮込み")]:
        timers.add(minutes, label)
    tool_mod.cancel_timer()
    assert len(timers.active()) == 2, "1本のはずが余分に消えた"
    timers.clear()


def test_1本のときは本数を言わない() -> None:
    """「1本を取り消した」は不自然。用途と長さで言う。"""
    timers.clear()
    timers.add(5, "お茶")
    text = tool_mod.cancel_timer(all=True)
    assert "お茶" in text and "本" not in text
    timers.clear()


def test_空なら空と言う() -> None:
    timers.clear()
    assert tool_mod.cancel_timer(all=True) == "動いているタイマーはない"


def test_スキーマに境界が書いてある() -> None:
    """「全部」と明示されたときだけ、と書いていないと単数まで巻き込む。"""
    spec = next(t for t in tool_mod.TOOLS if t["function"]["name"] == "cancel_timer")
    text = str(spec["function"])
    assert "全部" in text
    assert "明示" in text
