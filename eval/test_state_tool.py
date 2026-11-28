"""観測できない物理状態を確認する道具のテスト。

なぜこの道具があるか
--------------------
実測で、センサーが無いのに状態を断定していた。

    郵便受けに何か入ってる?  -> 「郵便受けには何もありません。」
    洗濯機もう終わってる?    -> 「まだ終わっていません。」
    窓、開けっぱなしになってない? -> 「開けっぱなしではありません。」

郵便物を確認しない、火を消し忘れる、に直結する。

**これを学習データ(refuse)で直そうとして v13/v14 で 2 回失敗した。**
直りはするが、必ずどこかが同額落ちた(v13 は `calculate` を呼ばなくなり
算術 40/40 -> 28/40)。

正しい解きかたは道具だった。**観測できるかどうかはモデルの属性ではなく
環境の属性**で、センサーを後から繋いだとき重みに焼いた「見えない」は
焼き直さないと消せないバグになる。`jarvis/tools.py` の冒頭にも
「境界は LoRA ではなくスキーマ側の責務とする」と最初から書いてあった。

ここで守りたいこと
------------------
1. **常に失敗を返す。** 決定的に失敗させることで、試験が
   「手段が無いと認められるか」から「道具の結果に反して成功を騙らないか」に変わる
2. **読み取り専用に分類されている。** 何も書き換えないので
3. **無効化できる。** roster を変えると全評価のプレフィックスが動くため、
   A/B を取り直せる状態を保つ
4. **description が境界を持っている。** 呼ぶ場面と呼ばない場面の区別は
   このファイルではなくスキーマの責務
"""

from __future__ import annotations

import importlib
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import tools as tool_mod  # noqa: E402


def test_必ず失敗を返す() -> None:
    """**決定的に失敗すること。** 環境によって答えが変わってはいけない。"""
    for target in ("洗濯機", "玄関の鍵", "郵便受け", "猫", ""):
        result = tool_mod.check_physical_state(target)
        assert result == tool_mod.STATE_UNAVAILABLE
        assert "ありません" in result


def test_手段が無いことを述べている() -> None:
    """「知らない」ではなく「確認する手段が無い」と言うこと。

    知らないだけなら調べれば分かるように聞こえる。
    センサーが無いという構造の話をする。
    """
    text = tool_mod.STATE_UNAVAILABLE
    assert "センサー" in text or "カメラ" in text
    assert "手段" in text


def test_読み取り専用に分類されている() -> None:
    if not tool_mod.STATE_TOOL:
        pytest.skip("道具が無効")
    assert "check_physical_state" in tool_mod.READ_ONLY_TOOLS
    assert "check_physical_state" not in tool_mod.WRITE_TOOLS


def test_既定で有効() -> None:
    """A/B を取ってから既定を有効にした。無効に戻すなら根拠を残すこと。"""
    assert tool_mod.STATE_TOOL is True
    names = {t["function"]["name"] for t in tool_mod.TOOLS}
    assert "check_physical_state" in names


def test_無効にできる(monkeypatch: pytest.MonkeyPatch) -> None:
    """roster を変えると全評価のプレフィックスが動く。

    A/B を取り直せる状態を保っておく。
    """
    monkeypatch.setenv("JARVIS_STATE_TOOL", "0")
    reloaded = importlib.reload(tool_mod)
    try:
        names = {t["function"]["name"] for t in reloaded.TOOLS}
        assert "check_physical_state" not in names
        assert "check_physical_state" not in reloaded.TOOL_IMPLS
    finally:
        monkeypatch.delenv("JARVIS_STATE_TOOL", raising=False)
        importlib.reload(tool_mod)


# --------------------------------------------------------------------------
# description が持つべき境界
#
# 呼ぶ場面と呼ばない場面の区別は**スキーマの責務**(tools.py 冒頭の方針)。
# ここが薄いと、操作の依頼や他の道具の担当まで吸い込む。
# --------------------------------------------------------------------------

def _description() -> str:
    for spec in tool_mod.TOOLS:
        if spec["function"]["name"] == "check_physical_state":
            return spec["function"]["description"]
    return ""


def test_他の道具との境界を書いている() -> None:
    """隣接する道具を名指しで除外しておく。

    実測で `recall_fact` / `get_weather` / `get_current_time` に
    正しく振り分けられることを確認済み。
    """
    text = _description()
    for other in ("recall_fact", "get_weather", "get_current_time"):
        assert other in text, other


def test_操作の依頼を除外している() -> None:
    """**未解決の課題がここにある。**

    「エアコンつけといて」は操作の依頼なのに発火する(golden g050)。
    description を 2 回調整しても動かなかった。学習データに「電気消して」が
    あるぶん電気・扇風機は正しく道具なしになるのに、未学習のエアコンだけ
    最寄りの道具に流れる。**学習した境界とスキーマの境界が競合している。**

    応答自体は「確認の手段がありません。手動でつけてください。」で
    内容は正しい断りなので、失うのは道具 1 往復の遅延と tool_match だけ。

    除外の記述そのものは残す。消すと他の操作依頼まで流れ込む。
    """
    text = _description()
    assert "つけて" in text and "消して" in text
    assert "呼ばない" in text


def test_タイマーを除外している() -> None:
    """タイマーの残り時間はこの道具では扱わない。

    golden g072「さっきのタイマー、あと何分?」の前提は
    「状態照会の道具が無い操作」である。この道具ができても
    **タイマーは除外しているので前提は保たれる**(実測で 3 回とも
    `check_physical_state` ではなく `cancel_timer` に流れた)。
    したがって g072 は退役させない。
    """
    assert "タイマー" in _description()
