"""合計の行を作る。"""

from trainbox.fmt_core import money_str


def total_line(value):
    """合計。"""
    return "合計 " + money_str(value)
