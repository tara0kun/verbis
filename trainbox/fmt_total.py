"""合計の行を作る。"""

from trainbox.fmt_core import as_money


def total_line(value):
    """合計。"""
    return "合計 " + as_money(value)
