from trainbox.draft_box import DraftBox


def test_boxes_are_independent():
    a, b = DraftBox(), DraftBox()
    a.keep("ひとつめ")
    assert a.count() == 1
    assert b.count() == 0
    assert b.latest() is None


def test_latest():
    box = DraftBox()
    box.keep("あ")
    box.keep("い")
    assert box.latest() == "い"
