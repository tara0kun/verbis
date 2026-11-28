"""faster-whisper による日本語音声認識と、押している間だけ録音する入力。

A1 の縦切りではまず push-to-talk を通す。wake word によるハンズフリー化は
その後に足す。順番をこうしているのは、録音と認識が正しく動くことを先に確かめないと、
wake word が誤検知しているのか認識が失敗しているのかを切り分けられないため。

VRAM の注意
-----------
Ollama が qwen3.5:4b を常駐させたまま(約 3.4GB)ここで Whisper を載せるので、
8GB の RTX 5060 では合計が効いてくる。``--device cpu`` で逃がせるようにしてあり、
実測は ``python -m jarvis.stt --bench`` で取れる。

自己テスト
----------
マイクが無くても検証できるよう、VOICEVOX で既知の文を合成して書き起こす
``--selftest`` を持たせている。実マイクの音質とは違うので絶対的な精度の指標には
ならないが、モデルの読み込みから書き起こしまでの経路が壊れていないかは確認できる。
"""

from __future__ import annotations

import io
import os
import pathlib
import sys
import time
import wave
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

__all__ = [
    "DEFAULT_MODEL",
    "Transcription",
    "ensure_cuda_dlls",
    "get_model",
    "record_until_enter",
    "record_until_silence",
    "transcribe",
    "transcribe_wav",
    "warmup",
]


def ensure_cuda_dlls() -> list[str]:
    """pip で入れた CUDA ランタイムの DLL を検索パスに加える(Windows のみ)。

    CTranslate2 は cuBLAS と cuDNN の DLL を実行時に読み込むが、
    CUDA Toolkit を入れていない環境では見つからず
    ``Library cublas64_12.dll is not found`` で落ちる。
    nvidia-cublas-cu12 / nvidia-cudnn-cu12 が site-packages に置く bin を
    ここで登録することで、Toolkit を入れずに済ませる。

    モデル読み込みより前に呼ぶ必要がある。

    Returns:
        実際に登録したディレクトリのリスト。
    """
    if sys.platform != "win32":
        return []

    root = pathlib.Path(__file__).resolve().parent.parent / ".venv" / "Lib" / "site-packages" / "nvidia"
    if not root.is_dir():
        # venv 外や別レイアウトで入っている場合は import 経路から探す。
        try:
            import nvidia

            root = pathlib.Path(nvidia.__file__).parent
        except ImportError:
            return []

    added: list[str] = []
    for bin_dir in sorted(root.glob("*/bin")):
        if not bin_dir.is_dir():
            continue
        path = str(bin_dir)
        # add_dll_directory だけでは足りない。CTranslate2 は DLL 名だけを渡して
        # LoadLibrary を呼ぶため、追加ディレクトリではなく通常の検索順序を辿る。
        # 実測で PATH に入れないと cublas64_12.dll が見つからなかった。
        os.add_dll_directory(path)
        if path not in os.environ.get("PATH", ""):
            os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
        added.append(path)
    return added

#: GPU があれば turbo。日本語は small 以下だと実用に届かないという調査結果に従う。
DEFAULT_MODEL: Final[str] = "large-v3-turbo"

SAMPLE_RATE: Final[int] = 16_000

_model: Any = None
_model_key: tuple[str, str, str] | None = None


@dataclass(frozen=True)
class Transcription:
    """書き起こし結果と所要時間。"""

    text: str
    load_ms: float
    infer_ms: float
    audio_s: float

    @property
    def realtime_factor(self) -> float:
        """音声長に対する処理時間の比。1 未満なら実時間より速い。"""
        return (self.infer_ms / 1000) / self.audio_s if self.audio_s else 0.0


def get_model(
    name: str = DEFAULT_MODEL,
    device: str = "cuda",
    compute_type: str = "float16",
) -> tuple[Any, float]:
    """WhisperModel を読み込む(同じ設定なら使い回す)。

    Returns:
        (モデル, 読み込みにかかったミリ秒)。使い回した場合は 0。
    """
    global _model, _model_key
    key = (name, device, compute_type)
    if _model is not None and _model_key == key:
        return _model, 0.0

    if device == "cuda":
        ensure_cuda_dlls()

    from faster_whisper import WhisperModel

    started = time.perf_counter()
    _model = WhisperModel(name, device=device, compute_type=compute_type)
    _model_key = key
    return _model, (time.perf_counter() - started) * 1000


def transcribe(
    audio: np.ndarray,
    model_name: str = DEFAULT_MODEL,
    device: str = "cuda",
    compute_type: str = "float16",
    language: str = "ja",
) -> Transcription:
    """float32 のモノラル波形(16kHz)を書き起こす。

    Args:
        audio: -1.0〜1.0 に正規化された 1 次元配列。
        model_name: Whisper のモデル名。
        device: "cuda" か "cpu"。
        compute_type: "float16" / "int8" など。
        language: 認識言語。日本語固定にすると言語推定のぶれが消える。

    Returns:
        書き起こし結果。
    """
    model, load_ms = get_model(model_name, device, compute_type)

    started = time.perf_counter()
    segments, _info = model.transcribe(
        audio,
        language=language,
        beam_size=5,
        # 無音区間を落とすと、押しっぱなしの前後に入る空白で幻聴が出るのを防げる。
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
    )
    text = "".join(segment.text for segment in segments).strip()
    infer_ms = (time.perf_counter() - started) * 1000

    return Transcription(
        text=text,
        load_ms=load_ms,
        infer_ms=infer_ms,
        audio_s=len(audio) / SAMPLE_RATE,
    )


def warmup(
    model_name: str = DEFAULT_MODEL,
    device: str = "cuda",
    compute_type: str = "float16",
) -> float:
    """無音を 1 回流してモデルと CUDA カーネルを温める。

    実測で、モデル読み込みに 4.3 秒、さらに**初回の推論に 10.8 秒**かかった
    (2 回目以降は 0.3 秒)。CUDA カーネルの初期化ぶんで、これを起動時に
    済ませておかないと最初の一言だけ極端に待たされる。

    Returns:
        ウォームアップに要したミリ秒。
    """
    started = time.perf_counter()
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    transcribe(silence, model_name=model_name, device=device, compute_type=compute_type)
    return (time.perf_counter() - started) * 1000


def transcribe_wav(wav_bytes: bytes, **kwargs: Any) -> Transcription:
    """wav バイト列を書き起こす。VOICEVOX の出力をそのまま渡せる。"""
    with wave.open(io.BytesIO(wav_bytes)) as wf:
        frames = wf.readframes(wf.getnframes())
        channels, width, rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()

    if width != 2:
        raise ValueError(f"16bit PCM のみ対応 (受け取った sampwidth={width})")

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        # Whisper は 16kHz 前提。線形補間で十分(音質より話速の維持が重要)。
        target_len = int(len(audio) * SAMPLE_RATE / rate)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, target_len), np.arange(len(audio)), audio
        ).astype(np.float32)

    return transcribe(audio, **kwargs)


def record_until_enter(device: int | None = None, max_seconds: float = 30.0) -> np.ndarray:
    """Enter が押されるまで録音する(push-to-talk の暫定形)。

    ホットキーの押下中だけ録るのが本来だが、それには追加の依存が要る。
    A1 の目的は「録って認識できる」ことの確認なので、まず Enter 区切りで通す。

    Args:
        device: 入力デバイス番号。None で既定。
        max_seconds: 保険の上限。

    Returns:
        16kHz モノラルの float32 配列。
    """
    import sounddevice as sd

    chunks: list[np.ndarray] = []
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=device,
        callback=lambda indata, frames, t, status: chunks.append(indata.copy()),
    )
    with stream:
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            pass

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(chunks).flatten()
    return audio[: int(max_seconds * SAMPLE_RATE)]


def record_until_silence(
    device: int | None = None,
    silence_seconds: float = 0.8,
    max_seconds: float = 20.0,
    start_timeout: float = 5.0,
    threshold: float = 0.015,
) -> np.ndarray:
    """話し始めを待ち、話し終わり(無音の継続)で自動的に止める。

    wake word の後に使う。押しっぱなしにする必要がないので、
    「ヘイ ジャービス」→ そのまま用件を言う、という流れになる。

    無音判定を音量だけで行っているのは依存を増やさないため。
    silero VAD のほうが正確だが、暗騒音が一定の室内では実用上これで足りる。
    誤って途中で切れる場合は silence_seconds か threshold を上げる。

    Args:
        device: 入力デバイス番号。
        silence_seconds: この長さだけ無音が続いたら終了とみなす。
        max_seconds: 保険の上限。
        start_timeout: 話し始めをこの秒数待って何も来なければ諦める。
        threshold: 無音とみなす RMS の上限。

    Returns:
        16kHz モノラルの float32 配列。何も録れなければ空配列。
    """
    import sounddevice as sd

    chunk = 1600  # 0.1 秒
    chunks: list[np.ndarray] = []
    speaking = False
    silent_for = 0.0
    elapsed = 0.0

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=device, blocksize=chunk
    ) as stream:
        while elapsed < max_seconds:
            frame, _ = stream.read(chunk)
            flat = frame.flatten()
            elapsed += len(flat) / SAMPLE_RATE
            rms = float(np.sqrt(np.mean(flat**2)))

            if rms >= threshold:
                speaking = True
                silent_for = 0.0
                chunks.append(flat)
                continue

            if not speaking:
                if elapsed >= start_timeout:
                    return np.zeros(0, dtype=np.float32)
                continue

            # 話し始めた後の無音。語間で切れないよう、無音も一定量は残す。
            silent_for += len(flat) / SAMPLE_RATE
            chunks.append(flat)
            if silent_for >= silence_seconds:
                break

    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def _selftest(device: str, compute_type: str, model_name: str) -> int:
    """VOICEVOX で合成した既知の文を書き起こし、経路の健全性を確かめる。"""
    from jarvis import tts

    if not tts.is_engine_running():
        print("VOICEVOX Engine が起動していないため自己テストできない", file=sys.stderr)
        return 1

    phrases = [
        "おはようございます",
        "今何時ですか",
        "明日の東京の天気を教えて",
        "三分のタイマーをかけて",
        "コーヒーはブラックが好きです",
    ]

    # Whisper は「三分」を「3分」と書き起こす。読み上げ由来の表記差であって
    # 誤認識ではないので、比較時に漢数字と算用数字を揃える。
    kansuji = str.maketrans("〇一二三四五六七八九", "0123456789")

    print(f"model={model_name} device={device} compute_type={compute_type}\n")
    total_infer = 0.0
    hits = 0
    for phrase in phrases:
        wav = tts.synthesize(phrase).wav
        result = transcribe_wav(
            wav, model_name=model_name, device=device, compute_type=compute_type
        )
        total_infer += result.infer_ms
        # 句読点と数字の表記ゆれを無視して、文字の並びが一致するかを見る。
        def norm(s: str) -> str:
            return "".join(ch for ch in s.translate(kansuji) if ch.isalnum())

        ok = norm(phrase) == norm(result.text)
        hits += ok
        if result.load_ms:
            print(f"  モデル読み込み {result.load_ms:.0f}ms")
        print(
            f"  [{'OK' if ok else 'NG'}] {result.infer_ms:>6.0f}ms "
            f"(音声 {result.audio_s:.1f}s / 実時間比 {result.realtime_factor:.2f})  "
            f"{result.text}"
        )
        if not ok:
            print(f"        期待: {phrase}")

    print(f"\n一致 {hits}/{len(phrases)} / 平均 {total_infer / len(phrases):.0f}ms")
    print("注: 合成音声での結果であり、実マイクの精度とは異なる")
    return 0


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="音声認識の動作確認")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--selftest", action="store_true", help="VOICEVOX 合成音で経路を確認")
    parser.add_argument("--bench", action="store_true", help="cuda と cpu を比較")
    parser.add_argument("--devices", action="store_true", help="入力デバイス一覧")
    args = parser.parse_args()

    if args.devices:
        import sounddevice as sd

        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                print(f"  [{i}] {d['name']} ch={d['max_input_channels']}")
        return 0

    if args.bench:
        for device, ctype in (("cuda", "float16"), ("cpu", "int8")):
            print(f"\n===== {device} / {ctype} =====")
            global _model, _model_key
            _model, _model_key = None, None
            _selftest(device, ctype, args.model)
        return 0

    if args.selftest:
        return _selftest(args.device, args.compute_type, args.model)

    print("録音します。話し終えたら Enter。")
    audio = record_until_enter()
    if not len(audio):
        print("録音できなかった")
        return 1
    result = transcribe(
        audio, model_name=args.model, device=args.device, compute_type=args.compute_type
    )
    print(f"認識 ({result.infer_ms:.0f}ms): {result.text}")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
