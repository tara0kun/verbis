"""A 社の手数料。"""

FEE = 100


def total(price):
    """手数料込み。"""
    return price + FEE
