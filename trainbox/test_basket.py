from trainbox.basket import add_item


def test_each_call_starts_empty():
    assert add_item("卵") == ["卵"]
    assert add_item("牛乳") == ["牛乳"]


def test_explicit_basket_is_used():
    bag = ["茶"]
    assert add_item("塩", bag) == ["茶", "塩"]
