"""範囲で絞る。"""


def between(values, low, high):
    """low 以上 high 以下。**両端を含む。**"""
    return [v for v in values if low <= v <= high]
