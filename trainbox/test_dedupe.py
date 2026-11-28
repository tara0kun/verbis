from trainbox.dedupe import unique


def test_keeps_first_occurrence():
    assert unique(["b", "a", "b", "c"]) == ["b", "a", "c"]


def test_empty():
    assert unique([]) == []
