"""write 側。"""

from trainbox.audit_core import build


def line(body):
    """1 行ぶん。"""
    return build("write", body)
