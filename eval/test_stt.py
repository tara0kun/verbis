"""音声認識まわりのテスト。

モデルを読み込む試験は遅い(初回は CUDA カーネルの初期化に 10 秒以上)ため、
既定では純粋関数と環境準備だけを検証し、実際の書き起こしは
``-m slow`` を明示したときだけ走らせる。

    python -m pytest eval/test_stt.py            … 速い分だけ
    python -m pytest eval/test_stt.py -m slow    … 実際に書き起こす
"""

from __future__ import annotations

import io
import pathlib
import sys
import wave

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from jarvis import stt  # noqa: E402


def _make_wav(samples: np.ndarray, rate: int, channels: int = 1) -> bytes:
    """テスト用の 16bit PCM wav を組み立てる。"""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    if channels > 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1).flatten()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_cudaのDLLディレクトリを解決できる() -> None:
    """pip 導入の CUDA ランタイムを見つけられること。

    ここが空だと ``Library cublas64_12.dll is not found`` で
    GPU 推論が落ちる。実際に踏んだ不具合の回帰。
    """
    added = stt.ensure_cuda_dlls()
    if sys.platform != "win32":
        pytest.skip("Windows 以外では不要")
    assert added, "CUDA ランタイムの bin が 1 つも見つからなかった"
    assert any("cublas" in path for path in added), f"cublas が無い: {added}"


def test_DLLディレクトリはPATHにも入る() -> None:
    """add_dll_directory だけでは CTranslate2 に効かないため PATH にも入れる。"""
    if sys.platform != "win32":
        pytest.skip("Windows 以外では不要")
    for path in stt.ensure_cuda_dlls():
        assert path in __import__("os").environ["PATH"], f"PATH に無い: {path}"


def test_何度呼んでもPATHが重複しない() -> None:
    if sys.platform != "win32":
        pytest.skip("Windows 以外では不要")
    import os

    stt.ensure_cuda_dlls()
    before = os.environ["PATH"].count("cublas")
    stt.ensure_cuda_dlls()
    assert os.environ["PATH"].count("cublas") == before


@pytest.mark.parametrize("rate", [8_000, 16_000, 44_100, 48_000])
def test_どの標本化周波数でも16kHzに揃う(rate: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """VOICEVOX は 24kHz、マイクは 44.1/48kHz で来るので変換が要る。"""
    captured: dict[str, np.ndarray] = {}
    monkeypatch.setattr(
        stt, "transcribe", lambda audio, **kw: captured.setdefault("audio", audio)
    )
    seconds = 0.5
    wav = _make_wav(np.zeros(int(rate * seconds), dtype=np.float32), rate)
    stt.transcribe_wav(wav)
    got = len(captured["audio"])
    expected = int(stt.SAMPLE_RATE * seconds)
    assert abs(got - expected) <= 2, f"{rate}Hz から変換して {got} サンプル(期待 {expected})"


def test_ステレオはモノラルに落ちる(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, np.ndarray] = {}
    monkeypatch.setattr(
        stt, "transcribe", lambda audio, **kw: captured.setdefault("audio", audio)
    )
    wav = _make_wav(np.zeros(16_000, dtype=np.float32), 16_000, channels=2)
    stt.transcribe_wav(wav)
    assert captured["audio"].ndim == 1
    assert len(captured["audio"]) == 16_000


def test_8bit音声は明示的に拒否する() -> None:
    """黙って壊れた波形を渡すより、対応していないと言うほうがよい。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(1)
        wf.setframerate(16_000)
        wf.writeframes(b"\x80" * 1000)
    with pytest.raises(ValueError, match="16bit"):
        stt.transcribe_wav(buf.getvalue())


@pytest.mark.slow
def test_合成音声を書き起こせる() -> None:
    """VOICEVOX で作った既知の文を書き起こし、経路全体を確認する。

    実マイクの音質とは違うので精度の指標にはならないが、
    モデル読み込みから書き起こしまでが壊れていないかは分かる。
    """
    from jarvis import tts

    if not tts.is_engine_running():
        pytest.skip("VOICEVOX Engine が起動していない")

    phrase = "明日の東京の天気を教えて"
    result = stt.transcribe_wav(tts.synthesize(phrase).wav)
    normalized = "".join(ch for ch in result.text if ch.isalnum())
    assert normalized == "".join(ch for ch in phrase if ch.isalnum()), (
        f"書き起こし: {result.text}"
    )
