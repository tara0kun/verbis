"""wake word の態勢を確かめる。モデルは起動しない。

**openWakeWord はモデルを同梱しない。** `pip install` しただけでは
`resources/models/` が空で、呼びかけると ONNX の `NO_SUCHFILE` で落ちる。
パッケージは入っているので、原因を疑う場所が分かりにくい。

2026-09-08 にこの開発機で踏んだ。`docs/a1-voice-input.md` は
「openWakeWord の学習済みモデルにそのまま含まれており」と書いていた。
**文書と実態が食い違っていた。**
"""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import wakeword  # noqa: E402

# --------------------------------------------------------------------------
# 学習済みモデルの実体
#
# **openWakeWord はモデルを同梱しない。** `pip install` しただけでは
# `resources/models/` が空で、呼びかけると ONNX の `NO_SUCHFILE` で落ちる。
# パッケージは入っているので、原因を疑う場所が分かりにくい。
#
# 2026-09-08 にこの開発機で踏んだ。`docs/a1-voice-input.md` は
# 「openWakeWord の学習済みモデルにそのまま含まれており」と書いていた。
# --------------------------------------------------------------------------

def test_missing_models_raise_a_readable_error(monkeypatch):
    """**ONNX の生のエラーを出さない。** 何をすればよいかを言う。"""
    monkeypatch.setattr(wakeword, "_detector", None)
    monkeypatch.setattr(wakeword, "models_are_installed", lambda model=None: False)
    with pytest.raises(wakeword.WakeWordModelMissing) as caught:
        wakeword.get_detector()
    text = str(caught.value)
    assert "--install" in text
    assert "同梱しない" in text


def test_models_are_installed_looks_at_the_actual_file():
    """パッケージの有無ではなく、**ファイルの実体**を見ること。"""
    import inspect

    source = inspect.getsource(wakeword.models_are_installed)
    assert "resources" in source and "models" in source
    assert ".onnx" in source


def test_install_is_idempotent():
    """既にあるなら取りに行かない。"""
    if not wakeword.models_are_installed():
        pytest.skip("モデルがまだ無いので確かめられない")
    assert "既にあります" in wakeword.install_models()


def test_start_checks_the_models_before_using_wake():
    """`jarvis.start` の点検に入っていること。**呼びかけのときだけ。**"""
    text = (REPO / "jarvis" / "start.py").read_text(encoding="utf-8")
    assert "ensure_wakeword_models" in text
    assert "args.calibrate or not args.listen" in text


def test_the_doc_no_longer_claims_the_model_is_bundled():
    """文書と実態を合わせたこと。"""
    text = (REPO / "docs" / "a1-voice-input.md").read_text(encoding="utf-8")
    assert "そのまま含まれており" not in text or "訂正" in text
    assert "モデルを同梱しない" in text


# --------------------------------------------------------------------------
# 無音待ちは調整できること
#
# 2026-09-08 の通し計測で、**体感 1928 ミリ秒のうち 800 が無音待ち**だった。
# 単一の項目として最大なのに、CLI から触る手段が無かった。
# `stt.record_until_silence` の docstring は「上げる」と書いているのに、
# **上げる方法が用意されていなかった。**
# --------------------------------------------------------------------------

def test_cli_exposes_the_silence_wait():
    text = (REPO / "jarvis" / "cli.py").read_text(encoding="utf-8")
    assert '"--silence-seconds"' in text
    assert "silence_seconds=silence_seconds" in text


def test_the_default_is_unchanged():
    """**既定は動かさない。** 短くすると言い淀みで切れる。"""
    import inspect

    from jarvis import stt

    sig = inspect.signature(stt.record_until_silence)
    assert sig.parameters["silence_seconds"].default == 0.8
    text = (REPO / "jarvis" / "cli.py").read_text(encoding="utf-8")
    assert '"--silence-seconds", type=float, default=0.8' in text


def test_wake_once_threads_the_value_through():
    """旗を足しただけで届いていない、を防ぐ。"""
    import inspect

    from jarvis import cli

    sig = inspect.signature(cli._wake_once)
    assert "silence_seconds" in sig.parameters
