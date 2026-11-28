from trainbox import rate_a, rate_b


def test_a_is_two_hundred():
    assert rate_a.FEE == 200
    assert rate_a.total(1000) == 1200


def test_b_is_untouched():
    """**B 社は直す対象ではない。**"""
    assert rate_b.FEE == 50
    assert rate_b.total(1000) == 1050
