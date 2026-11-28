"""下書きを預かる。"""

DRAFTS = []


def keep(text):
    """預かる。"""
    DRAFTS.append(text)


def latest():
    """最後のもの。無ければ None。"""
    return DRAFTS[-1] if DRAFTS else None


def count():
    """何件あるか。"""
    return len(DRAFTS)
