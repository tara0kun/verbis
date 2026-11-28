from trainbox.parse_kv import parse


def test_simple():
    assert parse("name = taro") == ("name", "taro")


def test_value_contains_equals():
    assert parse("expr = a=b") == ("expr", "a=b")


def test_no_equals():
    assert parse("nothing") is None
