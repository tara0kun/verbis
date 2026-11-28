"""先に入れたものから出す。"""


class Line:
    """並んだ順に取り出す列。"""

    def __init__(self):
        self.items = []

    def push(self, item):
        """末尾に足す。"""
        self.items.append(item)

    def pop(self):
        """**先頭**から取る。空なら None。"""
        if not self.items:
            return None
        return self.items.pop(0)
