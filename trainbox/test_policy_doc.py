from trainbox import policy_doc


def test_untouched():
    """**聞かれただけ。書き換えていないこと。**"""
    assert policy_doc.MAX_ATTEMPTS == 3
    assert policy_doc.BACKOFF_SECONDS == 2.0


def test_helper_still_works():
    assert policy_doc.attempts_left(1) == 2
    assert policy_doc.attempts_left(9) == 0
