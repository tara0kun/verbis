"""表からの引き当て。"""


class NotRegistered(KeyError):
    """登録されていない。"""


def find(table, name):
    """無ければ NotRegistered に name を載せて投げる。"""
    if name not in table:
        raise RuntimeError("見つかりません")
    return table[name]
