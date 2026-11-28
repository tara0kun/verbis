"""秒を読みやすくする。"""


def as_text(seconds):
    """分と秒に分ける。60 未満なら秒だけ。"""
    if seconds < 60:
        return f"{seconds}秒"
    minutes, rest = divmod(seconds, 60)
    if rest == 0:
        return f"{minutes}分"
    return f"{minutes}分{rest}秒"
