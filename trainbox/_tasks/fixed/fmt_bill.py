"""請求の行を作る。"""

from trainbox.fmt_core import as_money


def line(name, value):
    """1 行ぶん。"""
    return name + ": " + as_money(value)
