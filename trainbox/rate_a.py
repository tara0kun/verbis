"""A 社の手数料。"""

FEE = 200


def total(price):
    """手数料込み。"""
    return price + FEE
