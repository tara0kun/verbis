"""openWakeWord による wake word 検出。

題材が Jarvis なので、学習済みの ``hey_jarvis`` がそのまま使える。
日本語のカスタム wake word(「ジャービス」)は調査で Recall 71% と割に合わず、
差し替え可能な部品として口だけ空けてある。

実行は ONNX (CPU)。GPU は Ollama と Whisper で既に 7.4GB 使っており
余裕が 748MB しかないため、ここを CPU に置くのは必須に近い。

未確認だったこと
----------------
``hey_jarvis`` は英語話者の発音で学習されている。日本語話者が
「ヘイ、ジャービス」と言って反応するかは調査時点で分からなかったため、
``--selftest`` で VOICEVOX 合成音を使って実測できるようにした。
合成音と実際の声は違うので目安でしかないが、まったく反応しないのか
それなりに反応するのかは分かる。
"""

from __future__ import annotations

import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

__all__ = [
    "CHUNK_SAMPLES",
    "DEFAULT_MODEL",
    "DEFAULT_THRESHOLD",
    "calibrate",
    "SUGGESTED_PHRASE",
    "Detection",
    "get_detector",
    "scan_audio",
    "wait_for_wake",
]

#: 学習済みモデル名。openWakeWord が resources/models に配置するもの。
DEFAULT_MODEL: Final[str] = "hey_jarvis_v0.1"

#: 検出とみなすスコアの下限。
#:
#: openWakeWord の推奨は 0.5 だが、**日本語話者の発音では 0.5 に届かない**。
#: VOICEVOX 合成音での実測(docs/a1-voice-input.md):
#:   反応してほしい発話  0.079〜0.436
#:   反応してほしくない発話 0.000〜0.002
#: 分離は 186 倍あり、閾値 0.2 で検出 4/11・誤検出 0/8 だった。
#:
#: ただしこれは静かな合成音での話で、実際の部屋の暗騒音では誤検出側の
#: 下限が上がる。実マイクで測り直すまでの暫定値として 0.2 にしている。
#: 誤検出しても read-only の応答しか起きない設計が第一の防御。
DEFAULT_THRESHOLD: Final[float] = 0.2

#: 最も安定して検出された言い方。「ヘイ」を立てず平坦に言うほうが通る。
#: 3 話者で 0.393 / 0.460 / 0.435 と一貫していた。
SUGGESTED_PHRASE: Final[str] = "へいじゃーびす"

SAMPLE_RATE: Final[int] = 16_000

#: openWakeWord が想定する 1 フレーム(80ms)。
CHUNK_SAMPLES: Final[int] = 1280

_detector: Any = None


class WakeWordModelMissing(RuntimeError):
    """学習済みモデルの実体が無い。**パッケージの有無とは別の問題。**"""


@dataclass(frozen=True)
class Detection:
    """検出結果。"""

    detected: bool
    max_score: float
    at_second: float


def models_are_installed(model: str = DEFAULT_MODEL) -> bool:
    """学習済みモデルの実体があるか。

    **openWakeWord はモデルを同梱しない。** `pip install` しただけでは
    `resources/models/` が空で、`Model(...)` が ONNX の
    `NO_SUCHFILE` で落ちる。パッケージが入っているのに動かない状態になる。
    """
    try:
        import openwakeword
    except ImportError:
        return False
    root = pathlib.Path(openwakeword.__file__).parent / "resources" / "models"
    return (root / f"{model}.onnx").is_file()


def install_models() -> str:
    """学習済みモデルを取ってくる。**一度だけ要る。**

    Returns:
        何をしたかの一文。
    """
    if models_are_installed():
        return "wake word のモデルは既にあります"
    try:
        from openwakeword.utils import download_models

        download_models()
    except Exception as exc:  # noqa: BLE001
        return f"wake word のモデルを取得できませんでした({type(exc).__name__})"
    if not models_are_installed():
        return "wake word のモデルを取得しましたが、実体が見つかりません"
    return "wake word のモデルを取得しました"


def get_detector(model: str = DEFAULT_MODEL) -> Any:
    """openWakeWord の Model を返す(使い回す)。

    ONNX を明示するのは、tflite が Linux 前提で Windows では
    実行環境が整わないため。

    **モデルが無いときは ONNX の生のエラーを出さない。**
    2026-09-08 にこの開発機で踏んだ:

        NO_SUCHFILE : Load model from .../hey_jarvis_v0.1.onnx failed

    `docs/a1-voice-input.md` は「openWakeWord の学習済みモデルに
    そのまま含まれており」と書いていたが、**この機械には無かった。**
    パッケージは入っているので、そこを疑うのに時間がかかる。
    何をすればよいかを言う。
    """
    global _detector
    if _detector is None:
        if not models_are_installed(model):
            raise WakeWordModelMissing(
                f"wake word のモデル {model}.onnx がありません。"
                "openWakeWord はモデルを同梱しないので、一度だけ取得が要ります。"
                "python -m jarvis.wakeword --install を実行してください"
                "(python -m jarvis.start は自動で取得します)"
            )
        from openwakeword.model import Model

        _detector = Model(wakeword_models=[model], inference_framework="onnx")
    return _detector


def _to_int16(audio: np.ndarray) -> np.ndarray:
    """float32(-1..1)を openWakeWord が期待する int16 に変換する。"""
    if audio.dtype == np.int16:
        return audio
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


def scan_audio(
    audio: np.ndarray,
    model: str = DEFAULT_MODEL,
    threshold: float = DEFAULT_THRESHOLD,
) -> Detection:
    """録音済みの波形を走査して、wake word が含まれるかを調べる。

    Args:
        audio: 16kHz モノラル。float32 でも int16 でもよい。
        model: モデル名。
        threshold: 検出とみなすスコア。

    Returns:
        最大スコアと、それが出た時刻(秒)。
    """
    detector = get_detector(model)
    detector.reset()

    pcm = _to_int16(audio)
    best, best_at = 0.0, 0.0
    for start in range(0, len(pcm) - CHUNK_SAMPLES + 1, CHUNK_SAMPLES):
        scores = detector.predict(pcm[start : start + CHUNK_SAMPLES])
        score = float(max(scores.values())) if scores else 0.0
        if score > best:
            best, best_at = score, start / SAMPLE_RATE

    return Detection(detected=best >= threshold, max_score=best, at_second=best_at)


def wait_for_wake(
    model: str = DEFAULT_MODEL,
    threshold: float = DEFAULT_THRESHOLD,
    device: int | None = None,
    timeout: float | None = None,
    on_score: Any = None,
) -> Detection:
    """マイクを聞き続け、wake word を検出したら返す。

    Args:
        model: モデル名。
        threshold: 検出とみなすスコア。
        device: 入力デバイス番号。
        timeout: 秒。None なら無制限。
        on_score: 毎フレーム score を受け取る callable(表示用)。

    Returns:
        検出結果。timeout で抜けた場合は detected=False。
    """
    import sounddevice as sd

    detector = get_detector(model)
    detector.reset()
    started = time.perf_counter()
    best = 0.0

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="int16", device=device,
        blocksize=CHUNK_SAMPLES,
    ) as stream:
        while True:
            if timeout is not None and time.perf_counter() - started > timeout:
                return Detection(False, best, time.perf_counter() - started)

            frame, overflowed = stream.read(CHUNK_SAMPLES)
            if overflowed:
                # 取りこぼしたフレームは検出の連続性を壊すので状態を捨てる。
                detector.reset()
                continue

            scores = detector.predict(frame.flatten())
            score = float(max(scores.values())) if scores else 0.0
            best = max(best, score)
            if on_score is not None:
                on_score(score)
            if score >= threshold:
                return Detection(True, score, time.perf_counter() - started)




def calibrate(
    trials: int = 5,
    seconds: float = 4.0,
    device: int | None = None,
) -> dict[str, Any]:
    """実マイクで閾値を決めるための計測。

    **言ったときと言っていないときの両方**を測る。片方だけでは決まらない。

        言ったのに発火しない  → 閾値が高すぎる(呼んでも起きない)
        言っていないのに発火  → 閾値が低すぎる(勝手に起きる)

    既定の閾値は合成音声で決めた値なので、実際の部屋・声・生活音では
    違う数字になる。距離や騒音の条件を変えて何度か回すとよい。

    Args:
        trials: それぞれ何回試すか。
        seconds: 1 回あたりの録音の長さ。
        device: 入力デバイスの番号。省略すると既定。

    Returns:
        測った結果。`recommended` が推奨閾値(決められないときは None)。
    """
    positives: list[float] = []
    negatives: list[float] = []

    def collect(label: str, target: list[float], instruction: str) -> None:
        print(f"\n--- {label} を {trials} 回 ---")
        print(f"  {instruction}")
        for index in range(1, trials + 1):
            input(f"  [{index}/{trials}] 準備ができたら Enter を押してください…")
            result = wait_for_wake(
                threshold=1.1,          # 発火させずに最大スコアだけ取る
                device=device,
                timeout=seconds,
            )
            target.append(result.max_score)
            print(f"      最大スコア {result.max_score:.3f}")

    collect("呼びかけあり", positives,
            f"「{SUGGESTED_PHRASE}」と、いつもの距離・いつもの声で言ってください。")
    collect("呼びかけなし", negatives,
            "**呼びかけずに**、普通の会話やテレビの音など、"
            "実際にありそうな音を出してください。")

    worst_positive = min(positives) if positives else 0.0
    worst_negative = max(negatives) if negatives else 0.0

    print("\n=== 結果 ===")
    print(f"  呼びかけあり  最小 {worst_positive:.3f} / 最大 {max(positives):.3f}")
    print(f"  呼びかけなし  最大 {worst_negative:.3f} / 最小 {min(negatives):.3f}")

    if worst_positive <= worst_negative:
        print("\n  **重なっています。** この条件では安全な閾値がありません。")
        print("  マイクを近づける、雑音を減らす、別の呼びかけ語を試す、"
              "のいずれかが要ります。")
        recommended = None
    else:
        # 両者の間を取る。呼びかけ側に少し寄せるのは、
        # **呼んでも起きない**ほうが**勝手に起きる**より体感が悪いため。
        recommended = round(worst_negative + (worst_positive - worst_negative) * 0.4, 2)
        print(f"\n  推奨閾値 **{recommended}**")
        print(f"  (現在の既定は {DEFAULT_THRESHOLD})")
        print(f"\n  使い方: python -m jarvis.cli --wake --wake-threshold {recommended}")
        print("  この値でよければ jarvis/wakeword.py の DEFAULT_THRESHOLD を"
              "書き換えてください。")

    return {
        "positives": positives,
        "negatives": negatives,
        "worst_positive": worst_positive,
        "worst_negative": worst_negative,
        "recommended": recommended,
    }


def _selftest(threshold: float) -> int:
    """VOICEVOX 合成音で、日本語話者の発音に反応するかを調べる。

    英語話者の発音で学習されたモデルなので、日本語の「ヘイ ジャービス」で
    どの程度スコアが出るかは実測しないと分からない。
    """
    from jarvis import tts

    if not tts.is_engine_running():
        print("VOICEVOX Engine が起動していないため自己テストできない", file=sys.stderr)
        return 1

    positives = [
        "ヘイ、ジャービス",
        "ヘイ ジャービス",
        "へいじゃーびす",
        "ヘーイ、ジャーヴィス",
    ]
    negatives = [
        "おはようございます",
        "今日の天気を教えて",
        "ジャービス",  # wake word の後半だけ。単独では反応してほしくない
        "サービスの話をしよう",
    ]

    print(f"model={DEFAULT_MODEL} threshold={threshold}\n")
    print("=== 反応してほしい発話 ===")
    hits = 0
    for phrase in positives:
        wav = tts.synthesize(phrase).wav
        audio = _wav_to_array(wav)
        result = scan_audio(audio, threshold=threshold)
        hits += result.detected
        print(f"  [{'検出' if result.detected else '未検出'}] score={result.max_score:.3f}  {phrase}")

    print("\n=== 反応してほしくない発話 ===")
    false_alarms = 0
    for phrase in negatives:
        wav = tts.synthesize(phrase).wav
        audio = _wav_to_array(wav)
        result = scan_audio(audio, threshold=threshold)
        false_alarms += result.detected
        mark = "誤検出" if result.detected else "OK"
        print(f"  [{mark}] score={result.max_score:.3f}  {phrase}")

    print(f"\n検出 {hits}/{len(positives)} / 誤検出 {false_alarms}/{len(negatives)}")
    print("注: 合成音での結果。実際の声・マイク・距離では変わる")
    if hits == 0:
        print("\n=> 合成音ではまったく反応しない。実マイクで試すか、閾値を下げて再測定すること。")
    return 0


def _wav_to_array(wav_bytes: bytes) -> np.ndarray:
    """VOICEVOX の wav を 16kHz モノラル float32 に変換する。"""
    import io
    import wave

    from jarvis.stt import SAMPLE_RATE as STT_RATE

    with wave.open(io.BytesIO(wav_bytes)) as wf:
        frames = wf.readframes(wf.getnframes())
        channels, rate = wf.getnchannels(), wf.getframerate()

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != STT_RATE:
        target = int(len(audio) * STT_RATE / rate)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, target), np.arange(len(audio)), audio
        ).astype(np.float32)
    return audio


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="wake word 検出の動作確認")
    parser.add_argument("--selftest", action="store_true", help="VOICEVOX 合成音で確認")
    parser.add_argument("--listen", action="store_true", help="マイクで待ち受ける")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--mic", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--calibrate", action="store_true",
        help="実マイクで閾値を決める(呼びかけあり/なしの両方を測る)",
    )
    parser.add_argument("--trials", type=int, default=5, help="--calibrate の試行回数")
    parser.add_argument(
        "--install", action="store_true",
        help="学習済みモデルを取得する(openWakeWord は同梱しないので一度だけ要る)",
    )
    args = parser.parse_args()

    if args.install:
        print(install_models())
        return 0

    if args.calibrate:
        calibrate(trials=args.trials, device=args.mic)
        return 0

    if args.listen:
        print(f"「ヘイ ジャービス」と話しかけてください(閾値 {args.threshold}, {args.timeout}秒)")
        peak = [0.0]

        def show(score: float) -> None:
            if score > peak[0]:
                peak[0] = score
                print(f"\r  最大スコア {score:.3f}", end="", flush=True)

        result = wait_for_wake(
            threshold=args.threshold, device=args.mic, timeout=args.timeout, on_score=show
        )
        print()
        if result.detected:
            print(f"検出 score={result.max_score:.3f} ({result.at_second:.1f}秒)")
        else:
            print(f"時間切れ。最大スコア {result.max_score:.3f}")
        return 0

    return _selftest(args.threshold)


if __name__ == "__main__":
    sys.exit(_cli())
