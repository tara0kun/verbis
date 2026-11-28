"""学習が読む形に素材を並べる。

openWakeWord の `--augment_clips` は 4 つのディレクトリの `*.wav` を読む
(train.py を読んで確かめた):

    {output_dir}/{model_name}/positive_train
    {output_dir}/{model_name}/positive_test
    {output_dir}/{model_name}/negative_train
    {output_dir}/{model_name}/negative_test

**だから `--generate_clips` は飛ばせる。** 公式は piper でここを埋めるが、
日本語の声が揃わないので VOICEVOX で作ったものを置く。

train と test の分け方
----------------------
**スタイル単位で分ける。** ファイルをランダムに分けると、同じ話者の声が
train と test の両方に入り、test が甘くなる(同じ声を覚えただけで通る)。
話者ごとに分ければ「知らない声で通るか」を測れる。

VOICEVOX のスタイルは 127 種なので、**末尾 1 割を test に回す**。
ファイル名に `_s<id>_` が入っているので、そこから id を読む。

`--repeat` が要る理由
---------------------
**openWakeWord の `augmentation_rounds` は効いていない。** train.py は
増強の素を `[...wav の一覧...] * augmentation_rounds` と倍に増やすが、
特徴量を書くときは

    compute_features_from_generator(..., n_total=len(os.listdir(<wav の場所>)))

と**元の件数**を渡す。配列は n_total 件で確保されるので、増やした分は
捨てられる(実測: 正例 1035 件 -> 特徴量 1035 行)。得られるのは
「1 件につき 1 通りのランダム増強」で、設定した 4 通りではない。

**だから件数そのものを増やす。** `--repeat N` で同じ音を N 個の名前で
置くと `len(os.listdir)` が N 倍になり、**それぞれ別の増強を受ける。**
中身が同じでもハードリンクなら容量は増えない。
"""

from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import sys

#: ファイル名からスタイル id を拾う。生成側の命名に合わせる。
_STYLE = re.compile(r"_s(\d+)")

#: test に回すスタイルの割合。
TEST_RATIO: float = 0.1


def style_of(path: pathlib.Path) -> int | None:
    found = _STYLE.search(path.stem)
    return int(found.group(1)) if found else None


def split(clips: list[pathlib.Path],
          ratio: float) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    """**スタイル単位で**train と test に分ける。"""
    styles = sorted({s for s in (style_of(p) for p in clips) if s is not None})
    if not styles:
        cut = max(1, int(len(clips) * (1 - ratio)))
        return clips[:cut], clips[cut:]
    held = max(1, int(len(styles) * ratio))
    test_styles = set(styles[-held:])
    train = [p for p in clips if style_of(p) not in test_styles]
    test = [p for p in clips if style_of(p) in test_styles]
    return train, test


def place(clips: list[pathlib.Path], dest: pathlib.Path, link: bool,
          repeat: int = 1) -> int:
    """`dest` に並べる。`repeat` が 2 以上なら別名で何個も置く。

    **同じ音を複数の名前で置くのは無駄ではない。** train.py は
    `len(os.listdir)` で特徴量の件数を決めるので、名前が増えた分だけ
    **別のランダム増強**が掛かる(docstring の `--repeat` の項)。
    """
    dest.mkdir(parents=True, exist_ok=True)
    done = 0
    for src in clips:
        for i in range(repeat):
            name = src.name if i == 0 else f"{src.stem}_r{i}{src.suffix}"
            target = dest / name
            if target.exists():
                done += 1
                continue
            if link:
                try:
                    target.hardlink_to(src)
                    done += 1
                    continue
                except OSError:
                    pass    # 跨ぎなどで張れないときは写す
            shutil.copy2(src, target)
            done += 1
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positives", default="data/wake/positives")
    parser.add_argument("--negatives", default="data/wake/negatives")
    parser.add_argument("--out", default="wake_out/verbis",
                        help="{output_dir}/{model_name} に当たる場所")
    parser.add_argument("--ratio", type=float, default=TEST_RATIO)
    parser.add_argument("--copy", action="store_true",
                        help="ハードリンクではなく複製する")
    parser.add_argument("--repeat", type=int, default=1,
                        help="同じ音を何個の名前で置くか。"
                             "augmentation_rounds が効かないので"
                             "件数で散らばりを作る")
    args = parser.parse_args(argv)

    out = pathlib.Path(args.out)
    total = 0
    for kind, source in (("positive", args.positives),
                         ("negative", args.negatives)):
        clips = sorted(pathlib.Path(source).glob("*.wav"))
        if not clips:
            print(f"{kind}: wav がありません ({source})", file=sys.stderr)
            return 1
        train, test = split(clips, args.ratio)
        if not test:
            print(f"{kind}: test が空になりました。--ratio を上げてください",
                  file=sys.stderr)
            return 1
        # **test は増やさない。** 同じ音が何度も出ると評価が甘くなる。
        n_train = place(train, out / f"{kind}_train", not args.copy,
                        repeat=max(1, args.repeat))
        n_test = place(test, out / f"{kind}_test", not args.copy)
        styles = {s for s in (style_of(p) for p in clips) if s is not None}
        held = {s for s in (style_of(p) for p in test) if s is not None}
        print(f"{kind}: train {n_train} / test {n_test}"
              f"（スタイル {len(styles)} 種のうち {len(held)} 種を test に）")
        total += n_train + n_test

    print(f"計 {total} 件 -> {out}")
    print("**スタイル単位で分けてある。** ファイルをランダムに分けると"
          "同じ声が train と test の両方に入り、test が甘くなる")
    if args.repeat > 1:
        print(f"**train だけ {args.repeat} 倍に増やした。** 同じ音でも"
              f"別の増強が掛かる(augmentation_rounds が効かないため)。"
              f"test は増やしていない")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
