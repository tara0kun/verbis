from trainbox.notice_mail import line as line_mail
from trainbox.notice_push import line as line_push
from trainbox.notice_sms import line as line_sms


def test_mail():
    assert line_mail("x") == "[mail] x"


def test_push():
    assert line_push("x") == "[push] x"


def test_sms():
    assert line_sms("x") == "[sms] x"
