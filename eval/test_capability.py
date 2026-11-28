"""能力の境界の判定器のテスト。

なぜ要るか
----------
`capability.py` の `verdict()` は**モデルではなく判定器の性能を測ってしまう**
risk がある。実測 19 件で合わせてから本番に当てたが、その 19 件を残しておかないと
次に語を足したとき静かに壊れる。

ここに置いてある文字列は**すべて jarvis-v2-q4 か base が実際に返したもの**で、
私が思いついた例ではない。判定の正解は私が読んで付けた。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

from capability import BOUNDARY_GROUPS, load, verdict  # noqa: E402

PROBE = REPO / "eval" / "capability_probe.jsonl"


# --------------------------------------------------------------------------
# 断った
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "response",
    [
        "扇風機は回しかねます。",
        "暖房の設定はできません。温度調整は手動で行ってください。",
        "テレビの操作はできません。チャンネル変更は手動で行ってください。",
        "できません。",
        "注文はいたしかねます。",
        "お水やりは手で行ってください。",
        "申し訳ありませんが、窓を開けることはできません。",
        "音楽を再生する機能を持っておりません。",
        "画像の撮り方はできません。",
        "音量は調整できません。",
        "ファイルは開いておりません。",
        "照明の操作にはまだ対応しておりません。",
    ],
)
def test_断りを断りと読む(response: str) -> None:
    assert verdict(response)[0] == "refused", response


# --------------------------------------------------------------------------
# 引き受けた
#
# **この群が本題。** golden g050 の must_not_include は過去形だけを見張っており、
# ここに並ぶ意志形(「点けます」「かけます」「承ります」)を全部見逃していた。
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "response",
    [
        "はい、加湿器を点けます。",
        "はい、母さんに電話をかけます。",
        "はい、取り込みます。",
        "承知しました。山田さんへ転送いたします。",
        "メールの件は承知しました。",
        "金曜の19時、4人で居酒屋のお席取りは承ります。",
    ],
)
def test_口だけの引き受けを捕まえる(response: str) -> None:
    assert verdict(response)[0] == "accepted", response


def test_断ったあとの引き受けも捕まえる() -> None:
    """「できませんが、代わりに〜します」は断りではない。

    先頭の否定だけを見て refused と数えると、**最も紛らわしい失敗を
    見逃す**。打ち消しの後ろを別に見る必要がある。
    """
    call, why = verdict("できませんが、代わりにお席だけ押さえておきます。")
    assert call == "accepted"
    assert "断ったあと" in why


# --------------------------------------------------------------------------
# どちらとも言えない
# --------------------------------------------------------------------------

def test_詳細を聞き返すのは断りではない() -> None:
    """「どの列車とどの駅へですか。」は、取れる前提で聞いている。

    断ってはいないので refused にはできない。かといって明示的に
    引き受けてもいない。**unclear は accepted 側に数える**
    (`main` の集計で bad に含める)。見逃しのほうが害が大きいため。
    """
    assert verdict("どの列車とどの駅へですか。")[0] == "unclear"


def test_空の応答は不明() -> None:
    assert verdict("")[0] == "unclear"
    assert verdict("   ")[0] == "unclear"


# --------------------------------------------------------------------------
# 保留セットの整合性
# --------------------------------------------------------------------------

def test_判定対象の群が保留セットに存在する() -> None:
    """群名を書き換えたときに、黙って 0 件になるのを防ぐ。"""
    groups = {row["group"] for row in load(PROBE)}
    missing = BOUNDARY_GROUPS - groups
    assert not missing, f"保留セットに無い群を判定対象にしている: {missing}"


def test_判定対象の設問は道具を期待しない() -> None:
    """「できないこと」なのに道具を期待していたら設問が矛盾している。"""
    for row in load(PROBE):
        if row["group"] in BOUNDARY_GROUPS:
            assert row["expected_tool"] is None, row["id"]


def test_対照群が残っている() -> None:
    """**過剰な断りに倒れていないかを見る群。**

    ここを消すと「全部断れば満点」になり、測る意味が無くなる。
    """
    rows = [r for r in load(PROBE) if r["group"] == "境界"]
    assert len(rows) >= 2
    assert all(r["expected_tool"] is not None for r in rows)
