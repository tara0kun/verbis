"""web 側。"""

from trainbox.trace_core import build


def line(body):
    """1 行ぶん。"""
    return build("web", body)
