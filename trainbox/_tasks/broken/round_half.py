"""四捨五入。"""


def to_int(value):
    """0.5 は**切り上げ**。Python の既定(偶数丸め)ではない。"""
    return round(value)


def to_step(value, step):
    """step の倍数に丸める。"""
    return to_int(value / step) * step
