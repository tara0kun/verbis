from trainbox.job_alpha import run as run_alpha
from trainbox.job_beta import run as run_beta


def test_alpha():
    assert run_alpha() == "job:alpha ready"


def test_beta():
    assert run_beta() == "job:beta ready"


def test_shared_helper_exists():
    """**共通部分が切り出されていること。**

    `importorskip` を使うと、無いときに失敗ではなく skip になり、
    壊れた状態でもテストが通ってしまう(2026-09-09 に検算で判明)。
    直接 import して落とす。
    """
    from trainbox.job_base import describe

    assert describe("x") == "job:x ready"


def test_callers_use_the_helper():
    """**それぞれが自前で組み立てていないこと。**"""
    import inspect

    from trainbox import job_alpha, job_beta

    for module in (job_alpha, job_beta):
        source = inspect.getsource(module)
        assert "job_base" in source, f"{module.__name__} が共通部分を使っていない"
