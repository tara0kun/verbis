"""VOICEVOX Engine を使った音声合成。

音声アシスタントの体感を決めるのは合成が終わる時刻ではなく、最初の音が出る時刻。
そのため長い応答を一括で投げず、文単位に切って先頭から順に再生する
``speak_streaming`` を用意している。SYSTEM_PROMPT が応答を1〜3文に制限しているのは
この設計と対になっていて、文が短いほど最初の音が早く出る。

依存を増やさないため、再生は標準ライブラリの ``winsound`` を使う(Windows 専用)。
他 OS に移すときはここだけ差し替える。

VOICEVOX の利用にはクレジット表記が必要で、キャラクターごとに規約が異なる。
公開する成果物に音声を含める場合は ``docs/persona.md`` の注記を確認すること。
"""

from __future__ import annotations

import io
import re
import sys
import threading
import time
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final

import httpx

__all__ = [
    "DEFAULT_SPEAKER",
    "ENGINE_HOST",
    "MAX_SPOKEN",
    "SynthResult",
    "excerpt",
    "is_engine_running",
    "is_listening",
    "is_speaking",
    "listening",
    "list_speakers",
    "speak",
    "speak_streaming",
    "split_sentences",
    "synthesize",
    "try_speak",
]

#: マイクが開いている間は立てる印。**自分の声を聞き取らせない。**
#:
#: 見張りは背景から喋る。録音の最中に喋ると、その声をマイクが拾い、
#: 書き起こして自分の言葉に答えることになる。錠では防げない(録音は
#: 喋っていないので錠が空いている)。
_LISTENING: Final[threading.Event] = threading.Event()

#: 同時に喋らないための錠。
#:
#: **`winsound.PlaySound` は後から鳴らすと前の音を切る。** 見張りが
#: 背景から喋ると、利用者への返答が途中で切れる。錠で直列にする。
#:
#: 待たせたくない側(見張り)は `try_speak` を使う。塞がっていたら
#: **黙る。** 待って喋ると、そのころには画面がまた変わっている。
_SPEAKING: Final[threading.Lock] = threading.Lock()

ENGINE_HOST: Final[str] = "http://127.0.0.1:50021"

#: 既定の話者。玄野武宏(ノーマル)は落ち着いた青年男性で、執事の口調に合う。
#: 候補の比較は ``python -m jarvis.tts --list`` と ``--bench`` で行う。
DEFAULT_SPEAKER: Final[int] = 11

_TIMEOUT = httpx.Timeout(30.0, connect=5.0)

# 句点・感嘆符・疑問符で切る。閉じ括弧が続く場合はそこまでを1文に含める。
_SENTENCE_END = re.compile(r"(?<=[。！？!?])(?![」』）\)])")


@dataclass(frozen=True)
class SynthResult:
    """1 文ぶんの合成結果と所要時間。"""

    text: str
    wav: bytes
    synth_ms: float

    @property
    def duration_s(self) -> float:
        """再生時間(秒)。合成時間と比べると実時間比が分かる。"""
        with wave.open(io.BytesIO(self.wav)) as wf:
            return wf.getnframes() / wf.getframerate()


def is_engine_running(host: str = ENGINE_HOST) -> bool:
    """VOICEVOX Engine が応答するかを確かめる。"""
    try:
        httpx.get(f"{host}/version", timeout=3.0).raise_for_status()
    except (httpx.HTTPError, OSError):
        return False
    return True


def list_speakers(host: str = ENGINE_HOST) -> list[dict]:
    """話者とスタイルの一覧を返す。"""
    resp = httpx.get(f"{host}/speakers", timeout=_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def split_sentences(text: str) -> list[str]:
    """読み上げ単位に文を切る。

    最初の音を早く出すための分割で、意味の切れ目より発話の切れ目を優先する。

    Args:
        text: 応答本文。

    Returns:
        空文字を除いた文のリスト。区切り文字が無ければ全体を 1 要素で返す。
    """
    parts = [s.strip() for s in _SENTENCE_END.split(text.strip())]
    return [s for s in parts if s]


#: 声に出す上限(文字)。**規則ではなく保証。**
#:
#: system プロンプトに「1〜2文で答える」と書いてあるが、**守られない
#: ことがある。** 実画面で測ったら(2026-09-11)、6 問中 2 問が 120 字を
#: 超えた(最長 228 字)。prompt はお願いでしかないので、声に出す側で
#: 押さえる。
#:
#: 120 という数字は音声の実測から来ている(2026-09-08、体感 2 秒の予算に
#: 対し TTS は 1 文 0.4 秒。3 文を超えると読み上げだけで 1.5 秒を超える)。
MAX_SPOKEN: Final[int] = 120


def excerpt(text: str, limit: int = MAX_SPOKEN) -> str:
    """声に出す分だけ取り出す。**文の途中では切らない。**

    切った残りは端末に出ているので、聞き逃しても読める。

    1 文目が上限を超えていても、その 1 文は返す。途中で切ると
    意味が変わる(「回復してはいけません」が「回復して」になる)。
    """
    sentences = split_sentences(text)
    if not sentences:
        return text.strip()
    kept: list[str] = []
    total = 0
    for sentence in sentences:
        if kept and total + len(sentence) > limit:
            break
        kept.append(sentence)
        total += len(sentence)
    return "".join(kept)


def synthesize(text: str, speaker: int = DEFAULT_SPEAKER, host: str = ENGINE_HOST) -> SynthResult:
    """1 文を合成して wav バイト列を返す。

    Args:
        text: 読み上げる文。
        speaker: VOICEVOX のスタイル ID。
        host: Engine の URL。

    Returns:
        合成結果。``synth_ms`` は audio_query と synthesis の合計時間。
    """
    started = time.perf_counter()
    with httpx.Client(timeout=_TIMEOUT) as client:
        query = client.post(f"{host}/audio_query", params={"text": text, "speaker": speaker})
        query.raise_for_status()
        audio = client.post(
            f"{host}/synthesis",
            params={"speaker": speaker},
            json=query.json(),
            headers={"Content-Type": "application/json"},
        )
        audio.raise_for_status()
    elapsed = (time.perf_counter() - started) * 1000
    return SynthResult(text=text, wav=audio.content, synth_ms=elapsed)


def _play(wav: bytes) -> None:
    """wav バイト列を再生し終わるまで待つ。"""
    if sys.platform != "win32":
        raise RuntimeError("再生は Windows のみ対応。他 OS では synthesize() の結果を自前で鳴らすこと")
    import winsound

    winsound.PlaySound(wav, winsound.SND_MEMORY)


def is_speaking() -> bool:
    """いま誰かが喋っているか。"""
    return _SPEAKING.locked()


@contextmanager
def listening() -> Iterator[None]:
    """マイクを開けている間、**割り込みの読み上げを止める。**

    録音の最中に見張りが喋ると、その声を自分で聞き取ってしまう。
    利用者への返答(`speak` / `speak_streaming`)は止めない。返さない
    ほうが困るし、返答は録音が終わってから呼ばれる。
    """
    _LISTENING.set()
    # **鳴っている最中に開けない。** 印を立てるだけでは、すでに始まって
    # いる読み上げは止まらない。印を先に立てる(これ以上増えない)ことを
    # 確かめてから、いま鳴っているぶんが終わるのを待つ。
    with _SPEAKING:
        pass
    try:
        yield
    finally:
        _LISTENING.clear()


def is_listening() -> bool:
    """マイクが開いているか。"""
    return _LISTENING.is_set()


def speak(text: str, speaker: int = DEFAULT_SPEAKER, host: str = ENGINE_HOST) -> float:
    """テキスト全体を合成してから再生する。

    **他が喋っていれば待つ。** `winsound` は後から鳴らすと前を切るので、
    待たずに鳴らすと相手の言葉が途中で消える。

    Returns:
        最初の音が出るまでのミリ秒。
    """
    # **合成も錠の中でやる。** 合成は実測 2.4 秒かかる(VOICEVOX)。
    # 錠を再生の直前で取ると、その 2.4 秒は錠が空いていて、見張りが
    # 割り込める。実際に割り込まれた(2026-09-11)。単体試験は合成を
    # 即座に返す偽物にしていたので、この隙間が消えて通っていた。
    with _SPEAKING:
        result = synthesize(text, speaker, host)
        _play(result.wav)
    return result.synth_ms


def try_speak(text: str, speaker: int = DEFAULT_SPEAKER,
              host: str = ENGINE_HOST) -> bool:
    """喋れるなら喋る。**塞がっていたら黙る。**

    見張りのように、背景から割り込む側が使う。待って喋ると、そのころ
    には画面がまた変わっていて、古いことを言うことになる。

    Returns:
        喋ったか。
    """
    if _LISTENING.is_set():
        # **録音の最中は黙る。** 喋ると自分の声を聞き取ってしまう。
        return False
    if not _SPEAKING.acquire(blocking=False):
        return False
    try:
        _play(synthesize(text, speaker, host).wav)
    finally:
        _SPEAKING.release()
    return True


def speak_streaming(
    text: str,
    speaker: int = DEFAULT_SPEAKER,
    host: str = ENGINE_HOST,
    verbose: bool = False,
) -> float:
    """文単位に切って、先頭の文から順に合成・再生する。

    2 文目以降の合成は 1 文目の再生中に済ませたいが、``winsound`` の再生は
    同期呼び出しで戻らないため、ここでは単純な逐次実行に留めている。
    先読み合成を入れるのは A2 の課題。文が短ければ逐次でも十分実用になる。

    Args:
        text: 応答本文。
        speaker: スタイル ID。
        host: Engine の URL。
        verbose: 文ごとの合成時間を表示する。

    Returns:
        最初の音が出るまでのミリ秒(先頭文の合成時間)。
    """
    sentences = split_sentences(text)
    if not sentences:
        return 0.0

    # **文の間に割り込ませない。** 錠を文ごとに取り直すと、見張りが
    # 隙間に入って言葉が途中で入れ替わる。ひと続きとして押さえる。
    with _SPEAKING:
        return _speak_sentences(sentences, speaker, host, verbose)


def _speak_sentences(sentences: list[str], speaker: int, host: str,
                     verbose: bool) -> float:
    """文を順に合成して鳴らす。**錠は呼び出し側が持っていること。**"""
    first_ms = 0.0
    for index, sentence in enumerate(sentences):
        result = synthesize(sentence, speaker, host)
        if index == 0:
            first_ms = result.synth_ms
        if verbose:
            ratio = result.synth_ms / 1000 / result.duration_s if result.duration_s else 0
            print(
                f"    [{index + 1}/{len(sentences)}] 合成 {result.synth_ms:.0f}ms / "
                f"再生 {result.duration_s:.1f}s (実時間比 {ratio:.2f}) {sentence[:24]}"
            )
        _play(result.wav)
    return first_ms


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="VOICEVOX の動作確認と話者比較")
    parser.add_argument("--list", action="store_true", help="話者一覧を表示")
    parser.add_argument("--bench", action="store_true", help="執事候補の合成速度を比較")
    parser.add_argument("--say", help="読み上げるテキスト")
    parser.add_argument("--speaker", type=int, default=DEFAULT_SPEAKER)
    args = parser.parse_args()

    if not is_engine_running():
        print("VOICEVOX Engine が起動していない (http://127.0.0.1:50021)", file=sys.stderr)
        return 1

    if args.list:
        for sp in list_speakers():
            styles = ", ".join(f"{s['name']}({s['id']})" for s in sp["styles"])
            print(f"{sp['name']}: {styles}")
        return 0

    if args.bench:
        # 執事に合いそうな落ち着いた声を候補にする。実際に聞いて決めるのは人間の仕事。
        candidates = {11: "玄野武宏 ノーマル", 13: "青山龍星 ノーマル", 30: "No.7 アナウンス", 21: "剣崎雌雄"}
        sample = "承知しました。明日の東京は雨、降水確率は70パーセントです。傘をお持ちください。"
        print(f"サンプル {len(sample)} 文字 / {len(split_sentences(sample))} 文\n")
        for sid, name in candidates.items():
            try:
                total = sum(synthesize(s, sid).synth_ms for s in split_sentences(sample))
                head = synthesize(split_sentences(sample)[0], sid)
                print(f"  id={sid:<4} {name:<20} 全文 {total:>6.0f}ms / 先頭文 {head.synth_ms:>5.0f}ms")
            except httpx.HTTPError as exc:
                print(f"  id={sid:<4} {name:<20} 失敗: {exc}")
        return 0

    text = args.say or "はい、こちらジャービスです。ご用件をどうぞ。"
    first = speak_streaming(text, args.speaker, verbose=True)
    print(f"最初の音まで {first:.0f}ms")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
