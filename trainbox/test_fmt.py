from trainbox import fmt_core
from trainbox.fmt_bill import line
from trainbox.fmt_total import total_line


def test_new_name_exists():
    assert hasattr(fmt_core, "as_money")


def test_old_name_is_gone():
    assert not hasattr(fmt_core, "money_str")


def test_callers_updated():
    assert line("本", 1200) == "本: 1,200円"
    assert total_line(1200) == "合計 1,200円"
