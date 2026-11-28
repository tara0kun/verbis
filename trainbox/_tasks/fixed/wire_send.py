"""送る側。"""

CHUNK = 4096


def frames(size):
    """何回に分けて送るか。"""
    return (size + CHUNK - 1) // CHUNK
