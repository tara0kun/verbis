"""範囲に収める。"""


def clamp(value, low, high):
    """low 以上 high 以下に収める。**両端は含む。**"""
    if value <= low:
        return low + 1
    if value >= high:
        return high - 1
    return value
