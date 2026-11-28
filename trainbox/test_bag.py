from trainbox.bag import Bag


def test_two_bags_are_independent():
    a, b = Bag(), Bag()
    a.add("石", 2)
    assert a.count("石") == 2
    assert b.count("石") == 0


def test_describe():
    bag = Bag()
    assert bag.describe() == "からっぽ"
    bag.add("鍵")
    assert bag.describe() == "鍵×1"
