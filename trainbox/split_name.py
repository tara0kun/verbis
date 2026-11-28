"""氏名を分ける。"""


def split(full):
    """最初の空白で姓と名に分ける。空白が無ければ名だけ。"""
    if " " not in full:
        return ("", full)
    first, rest = full.split(" ", 1)
    return (first, rest)
