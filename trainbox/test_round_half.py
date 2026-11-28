from trainbox.round_half import to_int, to_step


def test_half_rounds_up():
    assert to_int(0.5) == 1
    assert to_int(1.5) == 2
    assert to_int(2.5) == 3


def test_negative_half():
    assert to_int(-0.5) == -1


def test_to_step_still_works():
    """**直すときにここを壊さないこと。**"""
    assert to_step(7, 5) == 5
    assert to_step(8, 5) == 10
