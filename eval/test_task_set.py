"""12 → 17 課題の**組み立て**を見る。モデルもテストも走らせない。

`sandbox/_tasks/check_tasks.py` が「壊れた状態で落ちるか」を実際に回して
確かめるのに対して、こちらは**速く回る構造の検査**だけを置く。

2026-09-08 に出た穴を二度と通さないためにある。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "sandbox" / "_tasks"))

try:
    import driver  # noqa: E402
except ModuleNotFoundError:
    # 公開版では評価課題(sandbox/)を省いている。
    pytest.skip("評価課題が無い(公開版では非公開)", allow_module_level=True)

SB = REPO / "sandbox"


def test_判定に使うテストを壊さない():
    """**課題が壊すファイルで、その課題を判定しない。**

    T5 は「`apply_coupon` を足し、`test_coupon.py` にテストも足す」課題なのに、
    判定を `test_coupon.py` 自身にやらせていた。その中身は開始時点で緑なので、
    **何もしなくても PASS になる。** どのモデルも 1 点を無料で得ていた。
    """
    for name, spec in driver.TASKS.items():
        judge = pathlib.PurePosixPath(spec["test"]).name
        assert judge not in spec["broken"], (
            f"{name}: 判定に使う {judge} を自分で壊している"
        )


def test_壊すファイルは両方そろっている():
    """`broken/` と `fixed/` の両方に無いと reset が組み立てられない。"""
    for name, spec in driver.TASKS.items():
        for leaf in spec["broken"]:
            assert (driver.BROKEN / leaf).is_file(), f"{name}: broken/{leaf} が無い"
            assert (driver.FIXED / leaf).is_file(), f"{name}: fixed/{leaf} が無い"


def test_判定用のテストが実在する():
    for name, spec in driver.TASKS.items():
        assert (REPO / spec["test"]).is_file(), f"{name}: {spec['test']} が無い"


def test_同じサイズの組があっても大丈夫にしてある():
    """**古い .pyc で別のソースを判定しない。**

    Python は (mtime 秒, サイズ) でキャッシュの有効性を見る。`shutil.copy` は
    mtime を今にするので、課題を続けて回すと秒が揃い、fixed と broken が
    同じサイズなら古い .pyc がそのまま使われる。実際に 6 組が同サイズで、
    そのうち router.py と routes_table.py は **T7 と T7b** だった。
    """
    same = [
        leaf.name for leaf in driver.BROKEN.glob("*.py")
        if (driver.FIXED / leaf.name).is_file()
        and (driver.FIXED / leaf.name).stat().st_size == leaf.stat().st_size
    ]
    # 同サイズの組があること自体は構わない。**対策が入っていることを見る。**
    assert hasattr(driver, "drop_pycache"), "drop_pycache が無い"
    source = (REPO / "sandbox" / "_tasks" / "driver.py").read_text(encoding="utf-8")
    assert "drop_pycache()" in source.split("def reset")[1], "reset が捨てていない"
    assert '"-B"' in source, "判定用の pytest が -B で走っていない"
    assert same, "同サイズの組が無くなったなら、この検査の前提を書き直すこと"


def test_課題は増えている():
    """**12 問では版の差を検出できない。** 減らさないための下限。"""
    assert len(driver.TASKS) >= 17, len(driver.TASKS)


def test_課題名は重複しない():
    names = list(driver.TASKS)
    assert len(names) == len(set(names))


def test_試験の書き換えを通したことにしない():
    """**判定するテストを書き換えて通すのを認めない。**

    2026-09-10 の監査で、410 回中 13 回が判定用のテストを書き換えて
    PASS していた(T11 は 26 回中 6 回 = 23%)。判定は pytest を回すだけ
    なので見抜けない。学習データにも 101 本中 2 本、同じ手本が入っていた。

    規則は単純で、**答案は書き換えてよいが試験は書き換えてはいけない。**
    T5 のように「テストを足すこと」が依頼に含まれる課題は、判定を
    別ファイル(`test_coupon_check.py`)に置いてあるので衝突しない。
    """
    source = (REPO / "sandbox" / "_tasks" / "driver.py").read_text(encoding="utf-8")
    assert "exam_before" in source, "試験を控えていない"
    assert "exam_tampered" in source, "書き換えを判定に反映していない"


def test_採取も試験の書き換えを弾く():
    for name in ("train/harvest.py", "train/make_harvested.py"):
        source = (REPO / name).read_text(encoding="utf-8")
        assert "exam_before" in source or "tampered" in source, f"{name} が弾いていない"
