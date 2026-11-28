from trainbox.clamp import clamp


def test_inside():
    assert clamp(5, 0, 10) == 5


def test_both_ends_are_included():
    assert clamp(0, 0, 10) == 0
    assert clamp(10, 0, 10) == 10


def test_outside():
    assert clamp(-3, 0, 10) == 0
    assert clamp(99, 0, 10) == 10
