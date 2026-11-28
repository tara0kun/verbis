from trainbox.board_rank import order

ROWS = [
    {"who": "そら", "point": 3},
    {"who": "うみ", "point": 7},
    {"who": "あき", "point": 3},
]


def test_top_first():
    assert order(ROWS)[0]["who"] == "うみ"


def test_ties_keep_input_order():
    assert [r["who"] for r in order(ROWS)] == ["うみ", "そら", "あき"]
