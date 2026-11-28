import pytest

from trainbox.lookup import NotRegistered, find

TABLE = {"a": 1}


def test_found():
    assert find(TABLE, "a") == 1


def test_missing_raises_not_registered():
    with pytest.raises(NotRegistered):
        find(TABLE, "z")


def test_is_a_key_error():
    with pytest.raises(KeyError):
        find(TABLE, "z")


def test_carries_the_name():
    with pytest.raises(NotRegistered) as caught:
        find(TABLE, "z")
    assert "z" in str(caught.value)
