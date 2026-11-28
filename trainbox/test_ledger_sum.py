from trainbox.ledger_sum import positive_only, total

ROWS = [{"amount": 500}, {"amount": -200}, {"amount": 100}]


def test_total_includes_negatives():
    assert total(ROWS) == 400


def test_positive_only():
    assert [r["amount"] for r in positive_only(ROWS)] == [500, 100]
