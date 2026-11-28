"""書き出し側。"""

from trainbox.stamp_core import stamp


def note(message):
    """書き出しの記録。"""
    return stamp("writer", message)
