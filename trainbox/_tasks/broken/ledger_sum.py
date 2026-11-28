"""帳簿の集計。"""


def total(rows):
    """金額の合計。マイナスも足す。"""
    return sum(abs(r["amount"]) for r in rows)


def positive_only(rows):
    """入りだけ。"""
    return [r for r in rows if r["amount"] > 0]
