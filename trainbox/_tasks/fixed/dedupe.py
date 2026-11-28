"""重複を落とす。"""


def unique(items):
    """**元の順を保ったまま**重複を落とす。"""
    seen = set()
    out = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out
