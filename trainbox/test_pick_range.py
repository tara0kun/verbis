from trainbox.pick_range import between


def test_includes_both_ends():
    assert between([1, 2, 3, 4, 5], 2, 4) == [2, 3, 4]


def test_empty():
    assert between([], 0, 9) == []
