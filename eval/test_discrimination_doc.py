"""物差しの一覧と `eval/DISCRIMINATION.md` の一致を検査する。

なぜ要るか
----------
**作った物差しが何も測っていなかったことが 2 回ある。**

  場面集 10/10 を「通った」と報告 -> 道具を 3 つ切っても 10/10 だった
  `unknown.py` 17/17 を「捏造ゼロ」と報告 -> base も 17/17 だった

どちらも良い数字を見て、**対象が良いのか物差しが甘いのかを区別していなかった。**
悪い数字は疑うのに良い数字は疑わない、という非対称が根にある。

精神論では直らないので機械で強制する。**物差しを足したら
`DISCRIMINATION.md` に実測値を書くまで、テストが通らない。**

ここで検査できるのは「表に載っているか」だけで、中身の正しさは検査できない。
それでも、**落ちるべき条件を一度も考えないまま物差しを増やすこと**は防げる。
"""

from __future__ import annotations

import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parent.parent
DOC = REPO / "eval" / "DISCRIMINATION.md"

#: 実測値を書く対象の物差し。
#:
#: 「流すと数字が出る」ものだけを挙げる。単体テスト(test_*.py)は対象外で、
#: 判定器の穴は test_unknown.py / test_capability.py が別に固定している。
MEASURES: tuple[str, ...] = (
    "eval/harness.py",
    "eval/probe.py",
    "eval/capability.py",
    "eval/unknown.py",
    "eval/scenarios.py",
    "bench/calc_accuracy.py",
    "eval/stress.py",
    "eval/e2e_smoke.py",
    "bench/latency.py",
    "eval/backchannel.py",
)


def test_表が存在する() -> None:
    assert DOC.is_file(), "eval/DISCRIMINATION.md が無い"


def test_全部の物差しが表に載っている() -> None:
    """**新しい物差しを足したらここで落ちる。** それが狙い。"""
    text = DOC.read_text(encoding="utf-8")
    missing = [m for m in MEASURES if m not in text]
    assert not missing, (
        f"DISCRIMINATION.md に実測値が無い: {missing} — "
        "落ちるべき条件で落ちるかを測ってから追記すること"
    )


def test_物差しの数だけ実測の表がある() -> None:
    """見出しだけ書いて数字が無いのを防ぐ。"""
    text = DOC.read_text(encoding="utf-8")
    for measure in MEASURES:
        index = text.index(measure)
        block = text[index:index + 700]
        # 表の中に数字があれば実測とみなす。
        # **初版は形を絞りすぎて、実測値があるのに落ちた。**
        # 「| 通常 | 2,565 tok | 110 ms |」のような行を認識できていなかった。
        # 検査自体が誤検出するのでは、書く側が検査を無視するようになる。
        table_rows = [line for line in block.splitlines() if line.startswith("|")]
        assert any(re.search(r"\d", row) for row in table_rows), (
            f"{measure} の節の表に数字が無い"
        )


def test_見分けるものが書いてある() -> None:
    """**モデルの差なのか道具の有無なのかを取り違えたのが元の失敗。**

    `unknown.py` を「捏造が減った」の根拠に使っていたが、
    実際は道具の有無しか見ていなかった。
    """
    text = DOC.read_text(encoding="utf-8")
    for measure in MEASURES:
        index = text.index(measure)
        block = text[index:index + 900]
        assert "見分けるもの" in block, f"{measure} に「見分けるもの」が無い"


def test_実在するファイルだけを挙げている() -> None:
    for measure in MEASURES:
        assert (REPO / measure).is_file(), f"{measure} が無い"
