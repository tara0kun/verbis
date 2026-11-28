"""mail 側。"""

from trainbox.notice_core import build


def line(body):
    """1 行ぶん。"""
    return build("mail", body)
