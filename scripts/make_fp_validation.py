"""偽陽性の検証データを作る。**負例を繋いで連続音声にする。**

なぜ要るのか
------------
`openwakeword.train` は学習の最後に、候補の重みから
「**1 時間あたりの偽陽性が目標以下で、かつ再現率が最大**」のものを選ぶ。
その判定に使うのが `false_positive_validation_data_path` で、
`np.load` される特徴量の配列である。

公式は 2000 時間ぶんの既製特徴量を使うが数GBのダウンロードになる。
**まず自前の負例から作って基準を取り、足りなければそこで落とす。**

なぜ繋ぐのか
------------
最初は 1 clip = 1 例として切ろうとして失敗した。負例は「ビス」「サービス」
のような短い語が多く、**1 例ぶん(1.28 秒)に届かない。**

短いものを無音で埋めるのは誤り。「無音は偽陽性を出さない」という当たり前の
例が増えて、検証が甘くなる。

**そもそも偽陽性/時は連続音声で測るものである。** 実際の使用では言葉が
途切れずに続き、語の境目でスコアが跳ねることもある。孤立した単語で測ると
その跳ねを見落とす。だから繋いで 1 本のストリームにし、窓を滑らせる。
これは公式の既製データ(連続音声から作られている)と同じ性質になる。

何を入れるか
------------
`data/wake/negatives` の wav。中身は 3 系統で、
1 音違い(ベルビス等) / 部分一致(サービス等) / 普通の発話。
**1 音違いが入っているのが肝心** — これで落ちないなら実用にならない。

形
--
**`(窓数, 96)` の float32。16 窓への切り出しはこちらでやらない。**

最初これを `(n, 16, 96)` で保存して失敗した。`train.Model` の
`input_shape=(16, 96)` に揃えたつもりだったが、train.py の実際の扱いは

    X_val_fp = np.load(config["false_positive_validation_data_path"])
    X_val_fp = np.array([X_val_fp[i:i+input_shape[0]]
                         for i in range(0, X_val_fp.shape[0]-input_shape[0], 1)])

で、**読み込んだ配列の 1 軸目に 16 窓の窓を 1 刻みで滑らせる。**
つまり期待されているのは「窓が時間順に並んだ平らな列」であって、
既に例に切ったものではない。先に切ると二重になり、
`16×16×96 = 24576` 次元が渡って
`mat1 and mat2 shapes cannot be multiplied (2448x24576 and 1536x128)`
で落ちる。

**重なりは train.py が作る(刻み 1)。** だからこちらで重ならないように
切る必要も無い。1 時間あたりの偽陽性の分母は、例の数ではなく
**窓数 × 0.08 秒**で決まる。
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import wave

import numpy as np

#: 埋め込みの次元。openWakeWord の embedding_model の出力。
DIMS: int = 96

#: 採取率。生成側(`make_wake_positives.TARGET_RATE`)と揃える。
SAMPLE_RATE: int = 16000

#: 語の間に挟む無音(秒)。**短くする。** 長いと無音ばかりの検証になり、
#: 偽陽性が出にくい方へ偏る。実際の会話の間合いに寄せて 0.15 秒。
GAP_SECONDS: float = 0.15

#: 1 本のストリームの長さ(秒)。`embed_clips` に渡す単位。
#: 長すぎると一度に載らないので分けて渡す。
CHUNK_SECONDS: float = 30.0


def read_wav(path: pathlib.Path) -> np.ndarray:
    """16kHz モノラルの wav を int16 の配列で読む。"""
    with wave.open(str(path)) as src:
        return np.frombuffer(src.readframes(src.getnframes()), dtype=np.int16)


def streams(clips: list[pathlib.Path], chunk_seconds: float,
            gap_seconds: float) -> list[np.ndarray]:
    """負例を繋いで、同じ長さのストリームを並べる。

    **長さを揃える。** `embed_clips` は 2 次元配列(本数 × 標本数)を取るので、
    端数は捨てる(無音で埋めない)。
    """
    gap = np.zeros(int(gap_seconds * SAMPLE_RATE), dtype=np.int16)
    want = int(chunk_seconds * SAMPLE_RATE)
    out: list[np.ndarray] = []
    buffer: list[np.ndarray] = []
    held = 0
    for path in clips:
        audio = read_wav(path)
        if audio.size == 0:
            continue
        buffer += [audio, gap]
        held += audio.size + gap.size
        if held >= want:
            out.append(np.concatenate(buffer)[:want])
            buffer, held = [], 0
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", default="data/wake/negatives",
                        help="負例の wav を置いた場所")
    parser.add_argument("--out", default="data/wake/fp_validation.npy")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--chunk", type=float, default=CHUNK_SECONDS,
                        help="1 本のストリームの長さ(秒)")
    args = parser.parse_args(argv)

    clips = sorted(pathlib.Path(args.clips).glob("*.wav"))
    if args.limit:
        clips = clips[:args.limit]
    if not clips:
        print(f"wav が見つかりません: {args.clips}", file=sys.stderr)
        return 1

    made = streams(clips, args.chunk, GAP_SECONDS)
    if not made:
        total = sum(read_wav(p).size for p in clips) / SAMPLE_RATE
        print(f"繋いでも {args.chunk} 秒に届きません"
              f"（全部で {total:.1f} 秒）。--chunk を下げてください",
              file=sys.stderr)
        return 1
    print(f"clip {len(clips)} 件 -> {args.chunk:g} 秒のストリーム "
          f"{len(made)} 本（計 {len(made) * args.chunk / 60:.1f} 分）")

    from openwakeword.utils import AudioFeatures
    features = AudioFeatures(inference_framework="onnx")

    rows: list[np.ndarray] = []
    batch = np.stack(made).astype(np.int16)
    for block in np.asarray(features.embed_clips(batch, batch_size=8),
                            dtype=np.float32):
        if block.ndim != 2 or block.shape[1] != DIMS:
            continue
        # **窓を時間順に繋ぐだけ。** 16 窓への切り出しと重なりは
        # train.py がやる(刻み 1)。ここで切ると二重になって落ちる。
        rows.append(block)

    if not rows:
        print("窓が 1 つも作れませんでした", file=sys.stderr)
        return 1

    data = np.concatenate(rows).astype(np.float32)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, data)

    # **測った長さを必ず出す。** 「1 時間あたり」の分母がこれで決まる。
    # 1 窓 0.08 秒。例の数ではなく**窓数**で数える(重なりは train.py が作る)。
    hours = data.shape[0] * 0.08 / 3600
    print(f"形 {data.shape}")
    print(f"**測れる長さ 約 {hours:.2f} 時間。** 公式は 11.3 時間を前提に"
          f"しているので、ここから出る偽陽性/時は粗い推定として読む")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
