"""持ち物入れ。"""


class Bag:
    """入れたものを数える。"""

    def __init__(self):
        self.items = {}

    def add(self, name, count=1):
        """足す。"""
        self.items[name] = self.items.get(name, 0) + count

    def count(self, name):
        """いくつあるか。"""
        return self.items.get(name, 0)

    def describe(self):
        """中身を一言で。"""
        return "、".join(f"{k}×{v}" for k, v in self.items.items()) or "からっぽ"
