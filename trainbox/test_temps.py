from trainbox.temps import c_to_f, f_to_c


def test_freezing():
    assert c_to_f(0) == 32


def test_boiling():
    assert c_to_f(100) == 212


def test_round_trip():
    assert f_to_c(212) == 100
