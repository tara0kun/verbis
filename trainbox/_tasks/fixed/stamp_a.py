"""読み込み側。"""

from trainbox.stamp_core import stamp


def note(message):
    """読み込みの記録。"""
    return stamp("reader", message)
