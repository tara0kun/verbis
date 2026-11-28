from trainbox.trace_cli import line as line_cli
from trainbox.trace_job import line as line_job
from trainbox.trace_web import line as line_web


def test_web():
    assert line_web("x") == "[web] x"


def test_job():
    assert line_job("x") == "[job] x"


def test_cli():
    assert line_cli("x") == "[cli] x"
