from trainbox.mask_card import mask


def test_masks_all_but_last_four():
    assert mask("1234567890123456") == "************3456"


def test_short_number_is_untouched():
    assert mask("12") == "12"


def test_exactly_four():
    assert mask("1234") == "1234"
