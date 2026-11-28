"""数をローマ数字にする。"""

TABLE = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]


def to_roman(number):
    """1 から 39 までを想定。"""
    out = ""
    for value, letter in TABLE:
        while number >= value:
            out += letter
            number -= value
    return out
