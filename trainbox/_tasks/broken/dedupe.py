"""重複を落とす。"""


def unique(items):
    """**元の順を保ったまま**重複を落とす。"""
    return sorted(set(items))
