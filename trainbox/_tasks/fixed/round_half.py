"""四捨五入。"""


def to_int(value):
    """0.5 は**切り上げ**。Python の既定(偶数丸め)ではない。"""
    return int(value + 0.5) if value >= 0 else -int(-value + 0.5)


def to_step(value, step):
    """step の倍数に丸める。"""
    return to_int(value / step) * step
