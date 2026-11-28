"""記憶を見る・1 件だけ消す経路のテスト。

なぜ要るか
----------
**中身を確認する手段が無いのに、全消しのボタンだけがあった。**

    /timers  動いているタイマーの残りを見る    <- ある
    /memories                                  <- **無かった**
    /forget  覚えたことを**全部**消す           <- これだけ

`memory.forget(fact_id)` は実装済みだったが、**リポジトリのどこからも
呼ばれていなかった**(唯一の呼び出しは `eval/test_memory.py` の中)。
ダッシュボードも `memory.count()` の数字しか出しておらず、中身を返す口が無い。

その結果、訂正すると矛盾が残り続けた。

    「父の誕生日は3月12日」-> 保存
    「父の誕生日は3月13日」-> 保存(訂正のつもり)
    recall_fact -> 「父の誕生日は3月13日、父の誕生日は3月12日」

**直すには覚えていること全部を捨てるしかなかった。**

固定するのは 2 つ。

1. **語だけでは消さない。** 「父の誕生日」で 2 件当たったとき、どちらを消すかは
   機械に決めさせない。番号を人が選ぶ
2. **消したものを言う。** 何が消えたか分からないまま進むのがいちばん危ない
"""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from jarvis import cli, memory  # noqa: E402


@pytest.fixture()
def stored(tmp_path):
    """訂正が並んで残っている状態を作る。"""
    memory.set_db_path(tmp_path / "facts.db")
    memory.remember("父の誕生日は3月12日", "家族")
    memory.remember("父の誕生日は3月13日", "家族")
    memory.remember("コーヒーより紅茶が好き", "飲み物の好み")
    yield
    memory.set_db_path(":memory:")


def test_一覧に全件と番号が出る(stored) -> None:
    """`list_memories` は音声向けに 3 件しか言わない。画面では全部見せる。"""
    out = cli._format_memories()
    assert "3件" in out
    for fact in ("父の誕生日は3月12日", "父の誕生日は3月13日", "コーヒーより紅茶が好き"):
        assert fact in out
    assert "/forget id" in out, "消し方が書かれていない"


def test_語で絞れる(stored) -> None:
    out = cli._format_memories("誕生日")
    assert "2件" in out
    assert "紅茶" not in out


def test_当たらない語でも落ちない(stored) -> None:
    out = cli._format_memories("存在しない語")
    assert "ありません" in out
    assert "3件" in out, "全体の件数を添えないと、記憶が消えたと誤解される"


def test_語だけでは消さない(stored) -> None:
    """**曖昧なまま消さない。** 候補を出すだけ。"""
    before = memory.count()
    out = cli._forget_command("/forget 誕生日")
    assert memory.count() == before, "語だけで消してしまっている"
    assert "2件" in out


def test_番号で1件だけ消える(stored) -> None:
    target = next(f for f in memory.all_facts() if "3月12日" in f.fact)
    out = cli._forget_command(f"/forget id {target.id}")
    assert "3月12日" in out, "**何を消したかを言っていない**"
    remaining = [f.fact for f in memory.all_facts()]
    assert "父の誕生日は3月12日" not in remaining
    assert "父の誕生日は3月13日" in remaining
    assert "コーヒーより紅茶が好き" in remaining


def test_無い番号は何も消さない(stored) -> None:
    before = memory.count()
    out = cli._forget_command("/forget id 9999")
    assert memory.count() == before
    assert "ありません" in out


def test_番号が数字でなければ断る(stored) -> None:
    before = memory.count()
    out = cli._forget_command("/forget id あいう")
    assert memory.count() == before
    assert "番号" in out


def test_全消しは従来どおり_yes_を要求する(stored) -> None:
    """**取り返しがつかないので確認を挟む。** 既存の挙動を壊さない。"""
    before = memory.count()
    out = cli._forget_command("/forget")
    assert memory.count() == before, "確認なしで消してしまっている"
    assert "/forget yes" in out
    assert "3件" in out

    cli._forget_command("/forget yes")
    assert memory.count() == 0


def test_記憶が無効なら触らない(tmp_path) -> None:
    memory.set_db_path(":memory:")
    assert "無効" in cli._format_memories()
    assert "無効" in cli._forget_command("/forget id 1")


def test_ヘルプに載っている() -> None:
    """**載っていないコマンドは無いのと同じ。**"""
    for token in ("/memories", "/forget id"):
        assert token in cli._HELP, f"{token} がヘルプに無い"
