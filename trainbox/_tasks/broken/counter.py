"""数を数える。"""

SEEN = {}


def hit(name):
    """1 つ数える。"""
    SEEN[name] = SEEN.get(name, 0) + 1


def times(name):
    """何回か。"""
    return SEEN.get(name, 0)


def top():
    """いちばん多いもの。無ければ None。"""
    if not SEEN:
        return None
    return max(SEEN, key=lambda k: SEEN[k])
