"""声をかけてから声が返るまでを、マイクなしで通しで測る。

なぜ要るか
----------
README は初日にこう書いた。

> **体感を決めるのは LLM ではなく、VAD の無音待ちと TTS 側**である。

**一度も測っていない。** `bench/latency.py` は LLM だけを測る。
Track A の完成の定義は「声をかけたら声で返る」なので、
そこを測らないまま「速い/遅い」を語ることはできない。

マイクを使わない作り
--------------------
VOICEVOX に**入力音声を作らせて**、それを経路に流す。

    VOICEVOX で発話を合成
      -> wakeword.scan_audio   起こせるか / 何 ms
      -> stt.transcribe_wav    何と聞き取ったか / 何 ms
      -> client.chat           prefill と decode
      -> tts.synthesize        最初の 1 文が音になるまで

**マイクとスピーカーだけが範囲外。** それ以外は本物の経路である。
人が起きていなくても、機材が変わっても、同じ手順で測り直せる。

無音待ちについて
----------------
`stt.record_until_silence` の `silence_seconds`(既定 0.8 秒)は
**発話が終わってから必ず足される固定費**で、合成音では再現できない。
測った値には含めず、予算の内訳として別に足して表示する。
**測っていないものを測ったことにしない。**

使い方:
    python bench/voice_chain.py --model jarvis-v18
    python bench/voice_chain.py --model jarvis-v18 --repeat 3
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import pathlib
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from eval.conditions import conditions  # noqa: E402
from jarvis import client as llm  # noqa: E402
from jarvis import stt, tts, wakeword  # noqa: E402
from jarvis.persona import SYSTEM_PROMPT  # noqa: E402
from jarvis.tools import TOOLS  # noqa: E402

DEFAULT_RESULTS = REPO / "bench" / "results"

#: 起こす言葉。`wakeword` の既定モデルが反応する語。
WAKE_PHRASE = "ジャービス"

#: 通しで測る発話。**道具を呼ぶものと呼ばないものを混ぜる。**
#: 道具を呼ぶと往復が 1 回増えるので、体感は別物になる。
UTTERANCES: tuple[tuple[str, str], ...] = (
    ("道具なし", "こんばんは"),
    ("道具なし", "今日はいい天気だったね"),
    ("道具あり", "いま何時"),
    ("道具あり", "三分のタイマーをかけて"),
)


@dataclass
class Leg:
    """経路の 1 区間ぶんの計測。"""

    label: str
    utterance: str
    wake_ms: float
    wake_score: float
    stt_ms: float
    heard: str
    llm_prefill_ms: float
    llm_decode_ms: float
    llm_total_ms: float
    reply: str
    tts_first_ms: float
    tts_total_ms: float
    sentences: int
    to_first_sound_ms: float


def _synth_input(text: str, speaker: int, host: str) -> bytes:
    """入力音声を作る。**マイクの代わり。**"""
    return tts.synthesize(f"{WAKE_PHRASE}、{text}", speaker=speaker, host=host).wav


def measure_one(
    label: str,
    utterance: str,
    *,
    model: str,
    speaker: int,
    host: str,
    threshold: float,
) -> Leg:
    """1 発話ぶん、経路を通して測る。"""
    wav = _synth_input(utterance, speaker, host)

    started = time.perf_counter()
    audio = wakeword._wav_to_array(wav)
    detection = wakeword.scan_audio(audio, threshold=threshold)
    wake_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    heard = stt.transcribe_wav(wav)
    stt_ms = (time.perf_counter() - started) * 1000

    # **聞き取った文をそのまま渡す。** 元の文を渡すと STT の誤りが隠れる。
    said = getattr(heard, "text", "") or utterance
    response = llm.chat(
        model,
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": said}],
        tools=TOOLS,
        temperature=0.0,
        num_predict=200,
        think=False,
        keep_alive="10m",
    )
    metrics = llm.metrics(response)
    reply = ((response.get("message") or {}).get("content") or "").strip()

    sentences = tts.split_sentences(reply) or [reply or "はい"]
    started = time.perf_counter()
    tts.synthesize(sentences[0], speaker=speaker, host=host)
    tts_first_ms = (time.perf_counter() - started) * 1000
    tts_total_ms = tts_first_ms
    for sentence in sentences[1:]:
        started = time.perf_counter()
        tts.synthesize(sentence, speaker=speaker, host=host)
        tts_total_ms += (time.perf_counter() - started) * 1000

    return Leg(
        label=label,
        utterance=utterance,
        wake_ms=round(wake_ms, 1),
        wake_score=round(float(getattr(detection, "score", 0.0) or 0.0), 3),
        stt_ms=round(stt_ms, 1),
        heard=said,
        llm_prefill_ms=round(float(metrics.get("prefill_ms") or 0.0), 1),
        llm_decode_ms=round(float(metrics.get("decode_ms") or 0.0), 1),
        llm_total_ms=round(float(metrics.get("total_ms") or 0.0), 1),
        reply=reply,
        tts_first_ms=round(tts_first_ms, 1),
        tts_total_ms=round(tts_total_ms, 1),
        sentences=len(sentences),
        # **最初の音が出るまで。** ここが体感。
        # wake は録音と並行なので足さない。
        to_first_sound_ms=round(
            stt_ms + float(metrics.get("total_ms") or 0.0) + tts_first_ms, 1
        ),
    )


def _report(legs: list[Leg], silence_seconds: float, budget_ms: float) -> None:
    """内訳と予算を出す。**測っていない固定費は別に足して見せる。**"""
    print()
    print(f"{'発話':<22}{'wake':>7}{'STT':>8}{'LLM':>9}{'TTS初':>8}{'最初の音':>10}")
    for leg in legs:
        print(f"{leg.utterance[:20]:<22}{leg.wake_ms:>7.0f}{leg.stt_ms:>8.0f}"
              f"{leg.llm_total_ms:>9.0f}{leg.tts_first_ms:>8.0f}"
              f"{leg.to_first_sound_ms:>10.0f}")

    def med(name: str) -> float:
        return statistics.median(getattr(leg, name) for leg in legs)

    first = med("to_first_sound_ms")
    print()
    print("中央値の内訳(ミリ秒)")
    print(f"  wake 検出   {med('wake_ms'):>8.0f}   録音と並行なので体感には乗らない")
    print(f"  STT         {med('stt_ms'):>8.0f}")
    print(f"  LLM         {med('llm_total_ms'):>8.0f}   "
          f"(prefill {med('llm_prefill_ms'):.0f} / decode {med('llm_decode_ms'):.0f})")
    print(f"  TTS 最初の1文 {med('tts_first_ms'):>6.0f}")
    print("  ---")
    print(f"  最初の音まで {first:>7.0f}")
    vad = silence_seconds * 1000
    print(f"  + 無音待ち   {vad:>8.0f}   **合成音では測れない固定費**"
          f"(record_until_silence の既定 {silence_seconds} 秒)")
    print(f"  = 体感       {first + vad:>8.0f}   予算 {budget_ms:.0f}")
    if first + vad > budget_ms:
        over = first + vad - budget_ms
        print(f"  **予算を {over:.0f} ミリ秒超えている**")
    # README が主張していたこと。数字で答える。
    parts = {"STT": med("stt_ms"), "LLM": med("llm_total_ms"),
             "TTS": med("tts_first_ms"), "無音待ち": vad}
    worst = max(parts, key=lambda k: parts[k])
    print()
    print(f"最も重いのは **{worst}**({parts[worst]:.0f} ミリ秒)")


def main(argv: list[str] | None = None) -> int:
    """通しで測って CSV に残す。"""
    parser = argparse.ArgumentParser(description="声をかけてから声が返るまでを測る")
    parser.add_argument("--model", default=llm.DEFAULT_MODEL)
    parser.add_argument("--speaker", type=int, default=tts.DEFAULT_SPEAKER)
    parser.add_argument("--host", default=tts.ENGINE_HOST)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--silence-seconds", type=float, default=0.8,
                        help="record_until_silence の無音待ち。予算の内訳に足す")
    parser.add_argument("--budget-ms", type=float, default=3000.0)
    parser.add_argument("--no-warmup", dest="warmup", action="store_false",
                        help="温めずに測る(**利用者が払わない費用が混ざる**)")
    parser.add_argument("--out-dir", default=str(DEFAULT_RESULTS))
    args = parser.parse_args(argv)

    if not tts.is_engine_running(args.host):
        print(f"VOICEVOX が {args.host} で動いていません。**入力音声を作れません。**")
        return 2

    # **先に温める。** CLI は起動時に LLM と STT の両方を温めている
    # (`jarvis/cli.py`)ので、温めていない 1 発目を混ぜると
    # **利用者が払わない費用を測ったことになる。**
    # 実測(2026-09-08)で、温めない 1 発目は STT 5.1 秒 + LLM 5.0 秒だった。
    if args.warmup:
        started = time.perf_counter()
        try:
            stt.warmup()
            llm.warmup(args.model, keep_alive="10m")
        except Exception as exc:  # noqa: BLE001
            print(f"温められませんでした({type(exc).__name__})")
        print(f"温め {(time.perf_counter() - started) * 1000:.0f} ミリ秒"
              "(起動時に済ませてある分。体感には乗らない)")

    legs: list[Leg] = []
    for _ in range(max(1, args.repeat)):
        for label, utterance in UTTERANCES:
            try:
                legs.append(measure_one(
                    label, utterance, model=args.model, speaker=args.speaker,
                    host=args.host, threshold=args.threshold,
                ))
            except Exception as exc:  # noqa: BLE001
                print(f"  {utterance}: 測れませんでした({type(exc).__name__}: {exc})")
    if not legs:
        print("1 件も測れませんでした")
        return 1

    _report(legs, args.silence_seconds, args.budget_ms)

    cond = conditions(args.model)
    rows: list[dict[str, Any]] = [{**asdict(leg), **cond} for leg in legs]
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    out = out_dir / f"voicechain-{args.model.replace(':', '-')}_{stamp}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
