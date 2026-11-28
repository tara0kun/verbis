from trainbox.split_name import split


def test_two_parts():
    assert split("山田 太郎") == ("山田", "太郎")


def test_middle_space_is_kept():
    assert split("山田 太郎 二世") == ("山田", "太郎 二世")


def test_no_space():
    assert split("たろう") == ("", "たろう")
