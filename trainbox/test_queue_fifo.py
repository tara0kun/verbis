from trainbox.queue_fifo import Line


def test_first_in_first_out():
    line = Line()
    line.push("a")
    line.push("b")
    assert line.pop() == "a"
    assert line.pop() == "b"


def test_empty_returns_none():
    assert Line().pop() is None
