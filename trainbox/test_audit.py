from trainbox.audit_read import line as line_read
from trainbox.audit_write import line as line_write


def test_read():
    assert line_read("x") == "[read] x"


def test_write():
    assert line_write("x") == "[write] x"
