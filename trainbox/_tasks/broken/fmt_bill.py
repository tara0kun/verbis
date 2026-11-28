"""請求の行を作る。"""

from trainbox.fmt_core import money_str


def line(name, value):
    """1 行ぶん。"""
    return name + ": " + money_str(value)
