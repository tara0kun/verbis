"""「ねえヴェルビス」を実声で録る。**1 本ずつ確かめて、悪いものは残さない。**

なぜ要るのか
------------
合成音(VOICEVOX)だけで学習したモデルは、**学習中の計測では再現率 76〜81%
なのに、学習に出ていない声で測ると 0%** だった(2026-10-24 の実測)。
偽陽性は 11.3 回/時で、「呼んでも鳴らず、呼んでいないのに鳴る」状態。

原因は素材が全部合成音であることと測れている。検査スクリプト自身が
「**この数字は合成音のもの。実マイクで呼んで測り直すまで採用の判断に
使わない**」と書いている。だから実声が要る。

この道具が守ること
------------------
**1 本ずつ確かめて、悪いものは保存しない。** 録り終えてから「全部無音
だった」と分かるのが最悪なので、録るたびに次を測って即座に出す:

- 最大振幅  … 小さすぎれば声が入っていない。大きすぎれば音割れ
- 無音でない区間の長さ … 「ねえヴェルビス」は 0.8〜1.5 秒に収まる
- 先頭と末尾の余白 … 言い切る前に切れていないか

**学習の形式に合わせる。** 16kHz・単チャンネル・16bit PCM。
`total_length: 32000`(= 2 秒)なので、**2 秒を超えると学習時に切られる**
(`augment_clips` は左詰めで切る)。1 本 2 秒の枠に収める。

**1 本ごとにファイルへ落とす。** 途中で落ちても、それまでの分は残る。

使い方
------
    python scripts/record_wake.py --count 40

Enter を押すと 2 秒録るので、その間に「ねえヴェルビス」と言う。
測った結果が出て、`y`(採用) / `r`(録り直し) / `q`(やめる) を選ぶ。

**声の幅を混ぜてください**(現地指定ではなく openWakeWord の作法):
普通の声・小さい声・早口・少し離れて、を散らすと実際の呼びかけに効く。
`--note` に書いた文字がファイル名に入るので、後から分けられる。
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
import wave

import numpy as np

#: 学習が要求する取り込み速度。**変えない。**
#: openWakeWord の特徴量抽出が 16kHz 前提で、違う速度だと無言で狂う。
RATE: int = 16000

#: 1 本の長さ(秒)。`total_length: 32000` = 2 秒に合わせる。
#: これを超えると学習時に左詰めで切られるので、枠内に収める。
SECONDS: float = 2.0

#: 声が入っていると認める最小の振幅(16bit の絶対値)。
#: **実測で決める値なので暫定。** 1 本目を録ったら出る数字を見て直す。
MIN_PEAK: int = 1500

#: 音割れとみなす振幅。16bit の上限は 32767。
CLIP_PEAK: int = 32000

#: 無音でないと認める振幅。区間の長さを測るのに使う。
VOICE_FLOOR: int = 400

#: 「ねえヴェルビス」が収まる長さ(秒)。外れたら録り直しを促す。
MIN_VOICE: float = 0.5
MAX_VOICE: float = 1.7


def measure(audio: np.ndarray) -> dict:
    """録った 1 本を測る。**判断はしない。数字を返すだけ。**"""
    peak = int(np.abs(audio).max()) if audio.size else 0
    loud = np.abs(audio) > VOICE_FLOOR
    if loud.any():
        first, last = int(np.argmax(loud)), int(len(loud) - np.argmax(loud[::-1]))
        voice = (last - first) / RATE
        head, tail = first / RATE, (len(loud) - last) / RATE
    else:
        voice = head = tail = 0.0
    return {"peak": peak, "voice": voice, "head": head, "tail": tail}


def verdict(m: dict) -> list[str]:
    """測った数字から**気になる点だけ**を挙げる。空なら問題なし。"""
    out = []
    if m["peak"] < MIN_PEAK:
        out.append(f"声が小さい(最大 {m['peak']} < {MIN_PEAK})。"
                   f"マイクに近づくか、もう少し大きく")
    if m["peak"] >= CLIP_PEAK:
        out.append(f"音割れ(最大 {m['peak']} >= {CLIP_PEAK})。少し離れて")
    if m["voice"] < MIN_VOICE:
        out.append(f"声の区間が短い({m['voice']:.2f}秒 < {MIN_VOICE}秒)。"
                   f"言い切れていないか、録り始める前に言っている")
    if m["voice"] > MAX_VOICE:
        out.append(f"声の区間が長い({m['voice']:.2f}秒 > {MAX_VOICE}秒)。"
                   f"周りの音を拾っているかも")
    if m["tail"] < 0.05 and m["voice"]:
        out.append("末尾に余白が無い。言い切る前に切れた可能性")
    return out


def save(audio: np.ndarray, path: pathlib.Path) -> None:
    """16kHz・単チャンネル・16bit で書く。**学習の形式に合わせる。**"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(RATE)
        fh.writeframes(audio.astype("<i2").tobytes())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=40,
                        help="録る本数(既定 40)")
    parser.add_argument("--out", default="data/wake/real",
                        help="置き場")
    parser.add_argument("--note", default="",
                        help="ファイル名に入れる覚書(例 small, fast)")
    parser.add_argument("--device", type=int, default=None,
                        help="入力機器の番号(既定はシステムの既定)")
    parser.add_argument("--list-devices", action="store_true",
                        help="機器を並べて終わる")
    args = parser.parse_args(argv)

    import sounddevice as sd

    if args.list_devices:
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                print(f"{i}: {d['name']} / {d['max_input_channels']}ch")
        return 0

    out = pathlib.Path(args.out)
    done = len(list(out.glob("*.wav"))) if out.exists() else 0
    frames = int(RATE * SECONDS)

    print(f"置き場: {out}（既に {done} 本）")
    print(f"1 本 {SECONDS:.0f} 秒・{RATE}Hz・単チャンネル")
    print("**Enter で録音が始まります。その間に「ねえヴェルビス」と言ってください。**")
    print("録り終わるたびに測って出します。y=採用 / r=録り直し / q=やめる\n")

    kept = 0
    while kept < args.count:
        try:
            input(f"[{kept + 1}/{args.count}] Enter で録音 > ")
        except EOFError:
            print("\n入力が閉じられたので終わります")
            break
        print("  録音中…", flush=True)
        audio = sd.rec(frames, samplerate=RATE, channels=1, dtype="int16",
                       device=args.device)
        sd.wait()
        audio = audio.reshape(-1)

        m = measure(audio)
        print(f"  最大 {m['peak']} / 声の区間 {m['voice']:.2f}秒 / "
              f"前余白 {m['head']:.2f}秒 / 後余白 {m['tail']:.2f}秒")
        for line in verdict(m):
            print(f"  **{line}**")
        if not verdict(m):
            print("  問題なし")

        try:
            ans = input("  y=採用 / r=録り直し / q=やめる > ").strip().lower()
        except EOFError:
            ans = "q"
        if ans == "q":
            break
        if ans == "r":
            continue
        stamp = time.strftime("%H%M%S")
        tag = f"_{args.note}" if args.note else ""
        path = out / f"verbis_{stamp}{tag}_{done + kept + 1:03d}.wav"
        save(audio, path)
        kept += 1
        print(f"  -> {path.name}（計 {done + kept} 本）\n")

    total = len(list(out.glob("*.wav"))) if out.exists() else 0
    print(f"\n採用 {kept} 本 / 置き場の合計 {total} 本")
    if total < 30:
        print("**30 本に届いていません。** 少ないと実声での測定が安定しません")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
