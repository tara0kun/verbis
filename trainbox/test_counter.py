from trainbox.counter import Counter


def test_two_counters_are_independent():
    a, b = Counter(), Counter()
    a.hit("x")
    a.hit("x")
    assert a.times("x") == 2
    assert b.times("x") == 0


def test_top():
    c = Counter()
    assert c.top() is None
    c.hit("a")
    c.hit("b")
    c.hit("b")
    assert c.top() == "b"
