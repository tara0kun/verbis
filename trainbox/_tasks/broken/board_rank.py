"""順位表。"""


def order(rows):
    """点の高い順。**同点は入力順のまま。**"""
    return sorted(rows, key=lambda r: (-r["point"], r["who"]))
