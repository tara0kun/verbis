"""学習したウェイクワードを測る。**合成音の数字は信用しない前提で測る。**

なぜ別に測るのか
----------------
`openwakeword.train` も学習の最後に評価するが、その数字は
**学習に使ったのと同じ合成音の分布**で出たものである。この repo は以前
「機械生成の学習データは 6 回とも手書きを超えられなかった。原因は発話を
想像して作っていたこと」と記録している。同じ罠があるので、

1. **train に出ていないスタイル**で測る(`positive_test` / `negative_test`)
2. **1 音違いの負例だけを切り出して**別に測る。ここで落ちないなら実用にならない
3. 既存の `hey_jarvis` と**同じ尺度で並べる**。改善したかを比べるため

この 3 つを出す。実マイクの数字はこれでも代わりにならないので、
最後は人が呼んで測る(段 5)。

出す数字
--------
`Recall` = 正例のうち閾値を越えた割合。呼んで反応する率。
`偽陽性/時` = 負例の連続音声 1 時間あたりに越えた回数。
**どちらか片方では判断できない。** 閾値を下げれば Recall は上がり
偽陽性も増えるので、必ず対で見る。
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
import wave

import numpy as np

#: 1 窓の長さ(秒)。openWakeWord の melspectrogram の刻み。
WINDOW_SECONDS: float = 0.08

# **語の一覧は生成側から読む。手で二重に持たない。**
# 2026-10-21、負例に「ねえ、ちょっといい」等を足したのに評価側の一覧を
# 直し忘れ、**156 件がどちらにも分類されない**状態になった。
# 幸い「分類できない件数」を出す行を入れていたので気づけたが、
# **同じ事実を 2 箇所に書けば必ずずれる。** 出どころを 1 つにする。
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from scripts.make_wake_negatives import (DOMAIN, NEAR,  # noqa: E402
                                         NEAR_SOUND, OVERLAP, PLAIN)

#: 1 音違いの負例。**日本語の語ではない。誰も言わない。**
#:
#: 置いた当初は「ここで落ちないなら実用にならない」と書いたが、
#: **それは言い過ぎだった。** これらは造語で、実際の発話に出てこない。
#: 2026-10-21 の実測では、ここを厳しく学習させると再現率が壊れた:
#:   造語 1143 件  -> 再現率 69.4% / 漏れ率 51.9%
#:   造語 10287 件 -> 再現率  2.9% / 漏れ率  0.8%
#: **存在しない脅威に再現率を払っていた。**
#: いまの位置づけは「感度を見る道具」。採用の判断には使わない。
NEAR_WORDS: tuple[str, ...] = NEAR

#: **実在する語**と普通の発話。**判断に使うのはこちら。**
#: ここで鳴るのは実害がある(人が本当に言う言葉で誤起動する)。
#: **2026-10-30 に 2 束足した。** 評価側の一覧を直し忘れると
#: 「どちらにも分類されない」が出る(2026-10-21 に 156 件でそれを踏んだ)。
#: `NEAR_SOUND` は実在するのに音が近い発話、`DOMAIN` はこの家で実際に
#: 話している領域の発話。**どちらも鳴れば実害がある側。**
REAL_WORDS: tuple[str, ...] = OVERLAP + PLAIN + NEAR_SOUND + DOMAIN


def read_wav(path: pathlib.Path) -> np.ndarray:
    with wave.open(str(path)) as src:
        return np.frombuffer(src.readframes(src.getnframes()), dtype=np.int16)


def peak_scores(model, clips: list[pathlib.Path]) -> list[float]:
    """clip ごとの最大スコア。**1 clip = 1 回の呼びかけとして数える。**"""
    out: list[float] = []
    for path in clips:
        audio = read_wav(path)
        model.reset()
        best = 0.0
        for start in range(0, max(1, len(audio) - 1280), 1280):
            got = model.predict(audio[start:start + 1280])
            if got:
                best = max(best, max(got.values()))
        out.append(best)
    return out


def fp_per_hour(model, clips: list[pathlib.Path],
                threshold: float) -> tuple[float, float]:
    """負例を繋いで 1 時間あたりの偽陽性を出す。

    **繋いで測る。** 孤立した単語だと語の境目の跳ねを見落とす。
    同じ跳ねを二度数えないよう、越えている間は 1 回として扱う。
    """
    gap = np.zeros(int(0.15 * 16000), dtype=np.int16)
    stream = np.concatenate(
        [x for path in clips for x in (read_wav(path), gap)])
    model.reset()
    hits = 0
    armed = True
    for start in range(0, len(stream) - 1280, 1280):
        got = model.predict(stream[start:start + 1280])
        score = max(got.values()) if got else 0.0
        if score >= threshold and armed:
            hits += 1
            armed = False
        elif score < threshold:
            armed = True
    hours = len(stream) / 16000 / 3600
    return (hits / hours if hours else 0.0), hours


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        help="学習した onnx")
    parser.add_argument("--stage", default="wake_out/verbis",
                        help="positive_test / negative_test のある場所")
    parser.add_argument("--thresholds", default="0.2,0.3,0.4,0.5",
                        help="並べて見る閾値")
    parser.add_argument("--baseline", default="hey_jarvis_v0.1",
                        help="同じ尺度で並べる既存モデル(空で省く)")
    args = parser.parse_args(argv)

    stage = pathlib.Path(args.stage)
    positives = sorted((stage / "positive_test").glob("*.wav"))
    negatives = sorted((stage / "negative_test").glob("*.wav"))
    if not positives or not negatives:
        print(f"test の wav がありません: {stage}", file=sys.stderr)
        return 1
    # **非実在語と実在語を分ける。** 混ぜると、造語で鳴ったせいで
    # 「使えない」と読み、実在語では平気だったことが見えなくなる。
    near = [p for p in negatives
            if any(p.stem.startswith(w) for w in NEAR_WORDS)]
    real = [p for p in negatives
            if any(p.stem.startswith(w) for w in REAL_WORDS)]
    other = [p for p in negatives if p not in set(near) | set(real)]
    if other:
        print(f"  （どちらにも分類できない負例 {len(other)} 件。"
              f"語の一覧と食い違っていないか確認が要る）")

    from openwakeword.model import Model

    def load(spec: str):
        return Model(wakeword_models=[spec], inference_framework="onnx")

    targets = [("学習したモデル", args.model)]
    if args.baseline:
        targets.append((f"既存 {args.baseline}", args.baseline))

    for label, spec in targets:
        try:
            model = load(spec)
        except Exception as exc:          # noqa: BLE001
            print(f"{label}: 読めません ({type(exc).__name__}: {exc})",
                  file=sys.stderr)
            continue
        pos = peak_scores(model, positives)
        print()
        print(f"=== {label} ===")
        print(f"  正例 {len(positives)} 件（train に出ていない"
              f"スタイルのみ）のスコア: "
              f"最小 {min(pos):.3f} / 中央 {float(np.median(pos)):.3f}"
              f" / 最大 {max(pos):.3f}")
        near_scores: list[float] = []
        real_scores: list[float] = []
        if near:
            near_scores = peak_scores(model, near)
            print(f"  1音違い(造語) {len(near)} 件: "
                  f"中央 {float(np.median(near_scores)):.3f}"
                  f" / 最大 {max(near_scores):.3f}"
                  f"  ※誰も言わない語。感度の目安で判断には使わない")
        if real:
            real_scores = peak_scores(model, real)
            print(f"  **実在語と普通の発話 {len(real)} 件**: "
                  f"中央 {float(np.median(real_scores)):.3f}"
                  f" / 最大 {max(real_scores):.3f}"
                  f"  ※ここで鳴ると実害がある")
        for text in args.thresholds.split(","):
            thr = float(text)
            recall = sum(1 for s in pos if s >= thr) / len(pos)
            rate, hours = fp_per_hour(model, negatives, thr)
            flag = ""
            if real_scores:
                bad = sum(1 for s in real_scores if s >= thr)
                flag += (f" / **実在語の誤起動 {bad}/{len(real_scores)}"
                         f"（{bad / len(real_scores):.1%}）**")
            if near_scores:
                leaked = sum(1 for s in near_scores if s >= thr)
                flag += (f" / 造語の漏れ {leaked / len(near_scores):.1%}")
            print(f"  閾値 {thr:.2f}: Recall {recall:6.1%}"
                  f" / 偽陽性 {rate:5.1f} 回/時{flag}")
        print(f"  （偽陽性は {hours * 60:.1f} 分の連続音声で測った粗い推定）")

    print()
    print("**この数字は合成音のもの。** 実マイクで呼んで測り直すまで"
          "採用の判断に使わない。閾値は Recall と偽陽性の対で選ぶ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
