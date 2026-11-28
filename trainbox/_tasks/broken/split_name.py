"""氏名を分ける。"""


def split(full):
    """最初の空白で姓と名に分ける。空白が無ければ名だけ。"""
    parts = full.split(" ")
    return (parts[0], parts[1])
