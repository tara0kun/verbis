"""カード番号を伏せる。"""


def mask(number):
    """**末尾 4 桁だけ**残して伏せる。"""
    if len(number) <= 4:
        return number
    return "*" * (len(number) - 4) + number[-4:]
