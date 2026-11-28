"""ゲーム支援で、声をかけてから声が返るまでを測る。**マイクなし。**

なぜ要るか
----------
`bench/voice_chain.py` は家事の経路を測る。ゲームの経路には**画面を見る
時間**が乗る。足し算で見積もっていたが、**足し算は測定ではない。**

呼びかけモードと常時モードで体感が変わるはずである。常時モードは
見張りが先に画面を読んでいるので、聞かれた時点で説明文が手元にある。

    呼びかけ  無音待ち + STT + 画面を見る + 助言 + TTS
    常時      無音待ち + STT +           助言 + TTS

**「常時は変化に気づける」とだけ説明してきたが、速さの理由でもある**
かどうかを、ここで確かめる。

マイクを使わない作り
--------------------
`voice_chain` と同じで、VOICEVOX に入力音声を作らせる。
**マイクとスピーカーだけが範囲外。** それ以外は本物の経路。

無音待ち(`record_until_silence` の既定 0.8 秒)は合成音では再現できない
固定費なので、測った値には含めず、予算の内訳として別に足す。

使い方
------
    python bench/game_chain.py
    python bench/game_chain.py --repeat 3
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

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import gamecoach, gamewatch, stt, tts  # noqa: E402

DEFAULT_RESULTS = REPO / "bench" / "results"

#: 起こす言葉。`voice_chain` と揃える。
WAKE_PHRASE = "ジャービス"

#: 測る発話。**画面を見る問いだけ。** 家事に回る問い(タイマー等)は
#: `voice_chain` の範囲である(`cli.wants_home`)。
UTTERANCES: tuple[str, ...] = (
    "いまどうすればいい",
    "この敵の弱点は",
    "次はどこへ行く",
)


@dataclass
class Leg:
    """1 発話ぶんの計測。"""

    mode: str
    utterance: str
    stt_ms: float
    heard: str
    look_ms: float
    advise_ms: float
    tools: str
    reply: str
    tts_first_ms: float
    to_first_sound_ms: float


def measure_one(utterance: str, *, watching: bool, speaker: int, host: str,
                cached: gamewatch.Sighting | None) -> Leg:
    """1 発話ぶん、経路を通して測る。

    Args:
        utterance: 話しかける文。
        watching: 常時モードか。**見張りが先に見ている前提。**
        speaker: VOICEVOX のスタイル ID。
        host: VOICEVOX の URL。
        cached: 常時モードで使い回す説明。呼びかけモードでは使わない。
    """
    wav = tts.synthesize(f"{WAKE_PHRASE}、{utterance}", speaker=speaker,
                         host=host).wav

    started = time.perf_counter()
    heard = stt.transcribe_wav(wav)
    stt_ms = (time.perf_counter() - started) * 1000
    said = getattr(heard, "text", "") or utterance

    look_ms = 0.0
    sighting = cached
    if not watching or sighting is None:
        started = time.perf_counter()
        sighting = gamewatch.describe(gamewatch.capture())
        look_ms = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    advice = gamecoach.advise(said, sighting_text=sighting.text,
                              game="Test Game", live_search=False)
    advise_ms = (time.perf_counter() - started) * 1000

    spoken = tts.excerpt(advice.text)
    sentences = tts.split_sentences(spoken) or [spoken or "はい"]
    started = time.perf_counter()
    tts.synthesize(sentences[0], speaker=speaker, host=host)
    tts_first_ms = (time.perf_counter() - started) * 1000

    return Leg(
        mode="常時" if watching else "呼びかけ",
        utterance=utterance,
        stt_ms=round(stt_ms, 1),
        heard=said,
        look_ms=round(look_ms, 1),
        advise_ms=round(advise_ms, 1),
        tools="/".join(advice.tools_used),
        reply=advice.text.replace("\n", " ")[:200],
        tts_first_ms=round(tts_first_ms, 1),
        # **最初の音が出るまで。** ここが体感(無音待ちは別に足す)。
        to_first_sound_ms=round(stt_ms + look_ms + advise_ms + tts_first_ms, 1),
    )


def _report(legs: list[Leg], silence_seconds: float, budget_ms: float) -> None:
    """内訳と予算を出す。**測っていない固定費は別に足して見せる。**"""
    print()
    print(f"{'見方':<8}{'発話':<20}{'STT':>7}{'見る':>8}{'助言':>8}"
          f"{'TTS初':>8}{'最初の音':>10}")
    for leg in legs:
        print(f"{leg.mode:<8}{leg.utterance[:18]:<20}{leg.stt_ms:>7.0f}"
              f"{leg.look_ms:>8.0f}{leg.advise_ms:>8.0f}"
              f"{leg.tts_first_ms:>8.0f}{leg.to_first_sound_ms:>10.0f}")

    vad = silence_seconds * 1000
    print()
    for mode in ("呼びかけ", "常時"):
        rows = [leg for leg in legs if leg.mode == mode]
        if not rows:
            continue
        first = statistics.median(leg.to_first_sound_ms for leg in rows)
        print(f"[{mode}] 中央値 最初の音まで {first:.0f}  "
              f"+ 無音待ち {vad:.0f} = 体感 {first + vad:.0f}  予算 {budget_ms:.0f}")
        if first + vad > budget_ms:
            print(f"         **予算を {first + vad - budget_ms:.0f} ミリ秒超えている**")
    print()
    print("**無音待ちは合成音では測れない固定費**"
          "(record_until_silence の既定)。測った値には含めていない")


def main(argv: list[str] | None = None) -> int:
    """通しで測って CSV に残す。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speaker", type=int, default=tts.DEFAULT_SPEAKER)
    parser.add_argument("--host", default=tts.ENGINE_HOST)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--silence-seconds", type=float, default=0.8)
    parser.add_argument("--budget-ms", type=float, default=3000.0)
    parser.add_argument("--out-dir", default=str(DEFAULT_RESULTS))
    args = parser.parse_args(argv)

    if not tts.is_engine_running(args.host):
        print(f"VOICEVOX が {args.host} で動いていません。**入力音声を作れません。**")
        return 2
    usable, why = gamewatch.is_available()
    if not usable:
        print(f"ゲーム支援を使えません: {why}")
        return 2

    # **先に温める。** 起動時に済ませてある費用を体感に混ぜない。
    started = time.perf_counter()
    try:
        stt.warmup()
        gamewatch.describe(gamewatch.capture())
        gamecoach.advise("温め", sighting_text="HP 1/1", live_search=False)
    except Exception as exc:  # noqa: BLE001
        print(f"温められませんでした({type(exc).__name__})")
    print(f"温め {(time.perf_counter() - started) * 1000:.0f} ミリ秒"
          "(起動時に済ませてある分。体感には乗らない)")

    legs: list[Leg] = []
    for _ in range(max(1, args.repeat)):
        # 常時モードの前提: 見張りが直前に読んでいる
        cached = gamewatch.describe(gamewatch.capture())
        for utterance in UTTERANCES:
            legs.append(measure_one(utterance, watching=False,
                                    speaker=args.speaker, host=args.host,
                                    cached=None))
            legs.append(measure_one(utterance, watching=True,
                                    speaker=args.speaker, host=args.host,
                                    cached=cached))

    _report(legs, args.silence_seconds, args.budget_ms)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = out_dir / f"gamechain_{stamp}.csv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(legs[0])))
        writer.writeheader()
        writer.writerows(asdict(leg) for leg in legs)
    print(f"\n{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
