"""買い物かご。"""


def add_item(name, into=None):
    """かごに足して返す。**呼ぶたびに新しいかごを作る。**"""
    if into is None:
        into = []
    into.append(name)
    return into
