"""表示用の整形。"""


def as_money(value):
    """3 桁区切りにして円を付ける。"""
    return f"{value:,}円"
