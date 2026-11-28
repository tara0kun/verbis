"""ウェイクワードの正例を VOICEVOX で作る。

なぜ合成音なのか
----------------
**人の録音では量が足りない。** openWakeWord の学習は正例を数千〜数万件
要求する。「ヴェルビス」と数万回言うのは現実的でないので、VOICEVOX の
話者とパラメータを振って量を作る。

**合成音だけで学習した結果は、実マイクで測り直すまで信用しない。**
この repo は以前「機械生成の学習データは 6 回とも手書きを超えられなかった。
原因は発話を想像して作っていたこと」と記録している。ここも同じ罠があり、
合成音の分布は実際の部屋の声とずれる。だから最後は実マイクで測る。

なぜ既存モデルが使えないか(実測 2026-10-21)
-------------------------------------------
`hey_jarvis_v0.1` で「ヴェルビス」を判定したスコアは 0.000 / 0.003 / 0.025
だった(閾値 0.2)。**音が似ていないので 1 桁足りない。** 文字列だけ変えると
呼んでも無反応になる。

出力
----
`out/` に 16kHz・モノラルの wav を並べる。openWakeWord の学習が読む形。
VOICEVOX は 24kHz で返すので、ここで落とす。
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
import urllib.error
import urllib.parse
import urllib.request
import wave

#: VOICEVOX エンジンの口。
ENGINE: str = "http://127.0.0.1:50021"

#: 学習が前提にする採取率。VOICEVOX は 24000 で返すので落とす。
TARGET_RATE: int = 16000

#: 振るパラメータ。**話者だけでは足りない**ので速さと高さも振る。
#: 実測(2026-10-21): スタイル 127 種 × 速さ 3 × 高さ 3 = 1143 通り、
#: 生成は 1 件 0.27 秒で全部で約 5 分。
SPEEDS: tuple[float, ...] = (0.85, 1.0, 1.15)
PITCHES: tuple[float, ...] = (-0.05, 0.0, 0.05)

#: 抑揚。**これを足した理由は実測。** 1143 件の正例では、
#: 2000 時間の一般負例と 10.7 時間の検証データを揃えても
#: Recall 0%(正例スコアの最大 0.009)で、一度も鳴らないモデルしか
#: 選ばれなかった。公式の手順が前提にしている 3 つのうち
#: 「正例の数」だけが依然 1 桁足りない。
#: **増強では発話の種類は増えない**(同じ音に別の雑音を掛けるだけ)ので、
#: 合成の軸そのものを増やす。
INTONATIONS: tuple[float, ...] = (0.9, 1.2)

#: アクセント位置の候補数。**値は実行時にモーラ数から作る。**
#: 「ヴェルビス」は VOICEVOX 上 3 モーラ(ヴェ / ル / ビ。「ス」は吸収される)で、
#: 4 を指定すると HTTP 500 になる。推測で 1..5 と決めてはいけない。
ACCENT_CHOICES: int = 3


def styles() -> list[int]:
    """使えるスタイル id を全部。"""
    with urllib.request.urlopen(f"{ENGINE}/speakers", timeout=30) as resp:
        speakers = json.loads(resp.read())
    return [s["id"] for sp in speakers for s in (sp.get("styles") or [])]


def ask_query(text: str, style: int) -> dict:
    """合成の指示書をもらう。アクセントもここに入っている。"""
    query = urllib.parse.urlencode({"text": text, "speaker": style})
    req = urllib.request.Request(f"{ENGINE}/audio_query?{query}", method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def recalc_pitch(phrases: list, style: int) -> list:
    """アクセントを変えたあとモーラの音高を作り直す。

    **これを飛ばすと音が変わらない。** `accent` を書き換えただけでは
    モーラごとの `pitch` が元のままなので、合成結果は同一になる。
    """
    body = json.dumps(phrases).encode("utf-8")
    req = urllib.request.Request(
        f"{ENGINE}/mora_pitch?speaker={style}", data=body, method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def accent_options(text: str, style: int,
                   want: int = ACCENT_CHOICES) -> list[int]:
    """アクセント位置の候補。**実際のモーラ数から作る。**

    1 つ目は VOICEVOX が自分で選んだ位置(自然な読み)。残りはそれ以外の
    位置から前から順に取る。**モーラ数を越える位置は入れない** —
    入れても黙って既定に戻され、同じ音が別の名前で増えるだけになる。
    """
    phrases = ask_query(text, style).get("accent_phrases") or []
    if not phrases:
        return [0]              # 0 は「指示書のまま触らない」
    moras = len(phrases[0].get("moras") or [])
    natural = int(phrases[0].get("accent") or 1)
    options = [natural]
    for pos in range(1, moras + 1):
        if len(options) >= want:
            break
        if pos != natural:
            options.append(pos)
    return options


def synth(text: str, style: int, speed: float, pitch: float,
          intonation: float = 1.0, accent: int = 0) -> bytes:
    """1 件合成して wav のバイト列を返す。

    `accent` が 0 のときは指示書のまま。**触らないことを 0 で表す** —
    None と 0 を混ぜると、ファイル名に書くときに型が揺れる。
    """
    spec = ask_query(text, style)
    spec["speedScale"] = speed
    spec["pitchScale"] = pitch
    spec["intonationScale"] = intonation
    if accent:
        for phrase in (spec.get("accent_phrases") or []):
            phrase["accent"] = accent
            break
        # **音高を作り直す。** `accent` は注記の欄で、実際に鳴る高さは
        # モーラごとの `pitch` が決める。書き換えただけでは再計算されず、
        # **音はまったく変わらない。**
        # 実測(2026-10-21): accent を 1/2/3/4 に変えて合成したら
        # 4 通りすべて同じハッシュ(dab7f2b0)だった。`/mora_pitch` を
        # 通すと 1 -> ff376827 / 2 -> dab7f2b0(自然と同じ) /
        # 3 -> dad3f1f5 と分かれた。
        # **6858 件を作ってから重複検査で気づいた**(4572 件が別名の同じ音)。
        spec["accent_phrases"] = recalc_pitch(spec["accent_phrases"], style)
    body = json.dumps(spec).encode("utf-8")
    req2 = urllib.request.Request(
        f"{ENGINE}/synthesis?speaker={style}", data=body, method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req2, timeout=120) as resp:
        return resp.read()


def to_16k(raw: bytes) -> tuple[bytes, int]:
    """24kHz の wav を 16kHz に落とす。**標準ライブラリだけで済ませる。**

    最近傍で間引くだけ。学習の前処理に高級な再標本化は要らない
    (openWakeWord 自体が melspectrogram に落とす)。
    """
    with wave.open(__import__("io").BytesIO(raw)) as src:
        frames = src.readframes(src.getnframes())
        rate, width, channels = (src.getframerate(), src.getsampwidth(),
                                 src.getnchannels())
    if rate == TARGET_RATE:
        return frames, channels
    import array
    samples = array.array("h")
    samples.frombytes(frames)
    step = rate / TARGET_RATE
    kept = array.array("h")
    pos = 0.0
    while int(pos) < len(samples):
        kept.append(samples[int(pos)])
        pos += step
    return kept.tobytes(), channels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="ねえヴェルビス",
                        help="言わせる語。**既定を長くした**(2026-10-21)")
    parser.add_argument("--out", default="data/wake/positives",
                        help="wav を並べる先")
    parser.add_argument("--limit", type=int, default=0,
                        help="この件数で打ち切る(0 で全部)")
    parser.add_argument("--overwrite", action="store_true",
                        help="既にある wav も作り直す。"
                             "**名前と中身が食い違っているときに使う**")
    args = parser.parse_args(argv)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    try:
        ids = styles()
    except (urllib.error.URLError, OSError) as exc:
        print(f"VOICEVOX に繋がりません ({type(exc).__name__})。"
              f"{ENGINE} で起動してください", file=sys.stderr)
        return 1

    # **アクセントの候補は 1 回だけ聞く。** 語が同じなら全スタイルで
    # モーラ数は同じなので、スタイルごとに問い合わせる必要がない。
    try:
        accents = accent_options(args.text, ids[0])
    except (urllib.error.URLError, OSError) as exc:
        print(f"アクセントを聞けません ({type(exc).__name__})", file=sys.stderr)
        return 1
    print(f"アクセント位置の候補: {accents}（1 つ目が自然な読み）")

    combos = list(itertools.product(ids, SPEEDS, PITCHES, INTONATIONS,
                                    accents))
    if args.limit:
        combos = combos[:args.limit]
    print(f"スタイル {len(ids)} 種 × 速さ {len(SPEEDS)} × 高さ {len(PITCHES)}"
          f" × 抑揚 {len(INTONATIONS)} × アクセント {len(accents)}"
          f" = {len(combos)} 件を作ります")

    made = failed = 0
    for style, speed, pitch, intonation, accent in combos:
        stem = (f"{args.text}_s{style}_v{speed}_p{pitch}"
                f"_i{intonation}_a{accent}").replace(".", "-")
        path = out / f"{stem}.wav"
        if path.exists() and not args.overwrite:
            made += 1
            continue
        try:
            raw = synth(args.text, style, speed, pitch, intonation, accent)
            frames, channels = to_16k(raw)
        except Exception as exc:              # noqa: BLE001
            failed += 1
            if failed <= 3:
                print(f"  失敗 style={style}: {type(exc).__name__}",
                      file=sys.stderr)
            continue
        with wave.open(str(path), "wb") as dst:
            dst.setnchannels(channels)
            dst.setsampwidth(2)
            dst.setframerate(TARGET_RATE)
            dst.writeframes(frames)
        made += 1
        if made % 200 == 0:
            print(f"  {made}/{len(combos)}")

    print(f"作成 {made} 件 / 失敗 {failed} 件 -> {out}")
    return 0 if made else 1


if __name__ == "__main__":
    raise SystemExit(main())
