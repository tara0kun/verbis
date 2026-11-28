"""下書きを預かる。"""


class DraftBox:
    """1 つの箱。**別の箱と中身を共有しない。**"""

    def __init__(self):
        self.drafts = []

    def keep(self, text):
        """預かる。"""
        self.drafts.append(text)

    def latest(self):
        """最後のもの。無ければ None。"""
        return self.drafts[-1] if self.drafts else None

    def count(self):
        """何件あるか。"""
        return len(self.drafts)
