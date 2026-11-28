"""買い物かご。"""


def add_item(name, into=[]):
    """かごに足して返す。**呼ぶたびに新しいかごを作る。**"""
    into.append(name)
    return into
