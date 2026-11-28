from trainbox.roman import to_roman


def test_small():
    assert to_roman(1) == "I"
    assert to_roman(4) == "IV"


def test_mid():
    assert to_roman(9) == "IX"
    assert to_roman(14) == "XIV"


def test_larger():
    assert to_roman(39) == "XXXIX"
