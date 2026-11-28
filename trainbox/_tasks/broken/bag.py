"""持ち物入れ。"""

ITEMS = {}


def add(name, count=1):
    """足す。"""
    ITEMS[name] = ITEMS.get(name, 0) + count


def count(name):
    """いくつあるか。"""
    return ITEMS.get(name, 0)


def describe():
    """中身を一言で。"""
    return "、".join(f"{k}×{v}" for k, v in ITEMS.items()) or "からっぽ"
