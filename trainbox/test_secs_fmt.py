from trainbox.secs_fmt import as_text


def test_under_a_minute():
    assert as_text(45) == "45秒"


def test_exact_minutes():
    assert as_text(120) == "2分"


def test_minutes_and_seconds():
    assert as_text(95) == "1分35秒"
