"""入れ子の深さを測る。"""


def depth(node):
    """葉は 1。**空の子リストで止まる。**"""
    kids = node.get("children") or []
    if not kids:
        return 1
    return 1 + max(depth(k) for k in kids)
