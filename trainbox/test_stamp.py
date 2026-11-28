from trainbox.stamp_a import note as note_a
from trainbox.stamp_b import note as note_b


def test_reader_says_reader():
    assert note_a("開いた") == "[reader] 開いた"


def test_writer_says_writer():
    assert note_b("閉じた") == "[writer] 閉じた"
