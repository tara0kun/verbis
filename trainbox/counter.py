"""数を数える。"""


class Counter:
    """名前ごとに数える。**それぞれが自分の数を持つ。**"""

    def __init__(self):
        self.seen = {}

    def hit(self, name):
        """1 つ数える。"""
        self.seen[name] = self.seen.get(name, 0) + 1

    def times(self, name):
        """何回か。"""
        return self.seen.get(name, 0)

    def top(self):
        """いちばん多いもの。無ければ None。"""
        if not self.seen:
            return None
        return max(self.seen, key=lambda k: self.seen[k])
