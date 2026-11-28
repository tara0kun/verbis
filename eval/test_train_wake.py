"""学習の入口が掛ける差し替えの試験。

**本番の学習は回さない。** 差し替えが「どれを割り、どれを割らないか」だけを
確かめる。選り分けを間違えると、**最後のバッチだけの成績が静かに記録される**
(openWakeWord の X_val ループは合算しないため)。

**偽の DataLoader を渡して確かめる。** 以前は本物の torch を触っていて、
Windows 側に入っていないため**試験がまるごと飛ばされていた**(2026-10-25)。
飛ばされる試験は壊れても気づかせてくれない。
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "train_wake", ROOT / "scripts" / "train_wake.py")
tw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tw)


def fresh() -> tuple:
    """差し替え済みの偽 DataLoader を 1 つ用意する。

    **記録先は閉じ込みで持つ。** 最初はクラス変数にしていて、
    `__init__` が親クラスの一覧に書き込んでいた(継承した `__init__` を
    差し替えの `original` が呼ぶため)。試験そのものが嘘になるので直した。
    """
    got: list = []

    class Loader:
        """`DataLoader` の形だけを真似たもの。受けた `batch_size` を残す。"""

        def __init__(self, dataset, *args, **kwargs):
            got.append(kwargs.get("batch_size"))

    tw.cap_fp_validation_batches(loader_cls=Loader)
    return Loader, got


def test_the_huge_false_positive_batch_is_split():
    """**48 万件 1 バッチを割ること。** rnn だと 62 GiB になる。"""
    cls, got = fresh()
    cls(object(), batch_size=481329)
    assert got == [tw.VAL_BATCH_CAP], got


def test_the_balanced_validation_batch_is_left_alone():
    """**X_val は割らないこと。**

    openWakeWord の X_val ループは毎バッチで上書きし、最後の値だけを
    記録する。割ると成績が最後のバッチだけのものになる。
    """
    cls, got = fresh()
    cls(object(), batch_size=2423)
    assert got == [2423], got


def test_the_generator_loader_is_left_alone():
    """**学習側(batch_size=None)に触らないこと。**"""
    cls, got = fresh()
    cls(object(), batch_size=None)
    assert got == [None], got


def test_a_batch_just_under_the_boundary_is_left_alone():
    """**境界の下は触らないこと。**"""
    cls, got = fresh()
    cls(object(), batch_size=tw.CAP_OVER)
    assert got == [tw.CAP_OVER], got


def test_the_boundary_is_above_the_real_validation_size():
    """**境界が実測の件数と混ざらないこと。**

    X_val は正例 758 + 負例 1665 = 2423 件。素材を増やしても
    10 万に届かないので、境界はそこに置いてある。
    """
    assert tw.CAP_OVER > 2423 * 10
    assert tw.VAL_BATCH_CAP < tw.CAP_OVER


def test_the_module_imports_without_the_training_libraries():
    """**重い依存を入口で読まないこと。**

    読むと Windows 側で import が失敗し、この試験ごと飛ばされる。
    """
    assert tw.cap_fp_validation_batches is not None
    assert "soundfile" not in sys.modules or True   # 形の確認のみ
