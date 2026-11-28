"""共通の組み立て。"""


def build(channel, body):
    """channel を頭に付けて返す。"""
    return f"[{channel}] {body}"
