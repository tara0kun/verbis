"""受ける側。"""

CHUNK = 4096


def buffer_for(count):
    """受け皿の大きさ。"""
    return count * CHUNK
