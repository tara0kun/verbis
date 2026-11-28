"""受ける側。"""

CHUNK = 8192


def buffer_for(count):
    """受け皿の大きさ。"""
    return count * CHUNK
