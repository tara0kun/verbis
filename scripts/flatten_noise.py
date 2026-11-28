"""背景雑音と残響の wav を**1 階層に平らに並べる。**

なぜ要るのか
------------
train.py はこの 2 つを

    rir_paths = [i.path for j in config["rir_paths"] for i in os.scandir(j)]
    background_paths.extend([i.path for i in os.scandir(background_path)] * rate)

と読む(655・660 行)。**`os.scandir` は 1 階層しか見ない。** 入れ子の
コーパス(MUSAN も RIRS_NOISES も入れ子)の上を指すと、**サブディレクトリ
そのものが「音声ファイル」として一覧に入る。**

その先の扱いは 2 つに分かれる:

  残響: `torchaudio.load(random.choice(RIR_paths))` に直接渡る。
        ディレクトリを渡せば落ちる(落ちるのはまだよい)
  背景: `torch_audiomentations.AddBackgroundNoise(background_paths=...)`
        に渡る。こちらはディレクトリも受けるので、**黙って動く。**
        動くが、こちらが意図した構成とは違うものが混ざる

**黙って動くほうが危ない。** 今日はこの型の失敗を何度も踏んだので、
平らに並べたうえで**中身を数えて確かめる。**

やること
--------
1. 指定の木から音声ファイルを再帰で集める
2. 出力先にハードリンクを張る(容量は増えない。張れなければ複製)
3. **採取率を確かめる。** 16kHz 以外が混ざると
   `AddBackgroundNoise(sample_rate=16000)` が扱いを誤る
4. 1 階層だけに何件並んだかを出す

使い方
------
    python scripts/flatten_noise.py --src wake_out/noise/RIRS_NOISES \\
        --out wake_out/noise/rir --kind rir
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys
import wave

#: 拾う拡張子。`torchaudio` / `soundfile` が読めるもの。
SUFFIXES: tuple[str, ...] = (".wav", ".flac", ".ogg", ".mp3")

#: 学習が前提にする採取率。
TARGET_RATE: int = 16000


def rate_of(path: pathlib.Path) -> int | None:
    """wav の採取率。読めなければ None(wav 以外は確かめない)。"""
    if path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path)) as src:
            return src.getframerate()
    except Exception:              # noqa: BLE001
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, help="探す木の根")
    parser.add_argument("--out", required=True, help="平らに並べる先")
    parser.add_argument("--kind", default="noise",
                        help="名前の頭に付ける語(由来を残すため)")
    parser.add_argument("--limit", type=int, default=0,
                        help="この件数で打ち切る(0 で全部)")
    parser.add_argument("--copy", action="store_true",
                        help="ハードリンクではなく複製する")
    args = parser.parse_args(argv)

    src = pathlib.Path(args.src)
    if not src.exists():
        print(f"元が無い: {src}", file=sys.stderr)
        return 1
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    found = [p for p in sorted(src.rglob("*"))
             if p.is_file() and p.suffix.lower() in SUFFIXES]
    if args.limit:
        found = found[:args.limit]
    if not found:
        print(f"音声ファイルが見つからない: {src}", file=sys.stderr)
        return 1

    placed = 0
    rates: dict[int, int] = {}
    unknown = 0
    for i, path in enumerate(found):
        rate = rate_of(path)
        if rate is None:
            unknown += 1
        else:
            rates[rate] = rates.get(rate, 0) + 1
        # 由来が追えるように、元の相対パスを名前に畳む
        rel = path.relative_to(src).as_posix().replace("/", "_")
        target = out / f"{args.kind}_{i:06d}_{rel}"
        if target.exists():
            placed += 1
            continue
        if not args.copy:
            try:
                target.hardlink_to(path)
                placed += 1
                continue
            except OSError:
                pass        # 跨ぎなどで張れないときは写す
        shutil.copy2(path, target)
        placed += 1

    # **1 階層だけを数える。** train.py が見るのはここだけ。
    entries = list(out.iterdir())
    files = [p for p in entries if p.is_file()]
    dirs = [p for p in entries if p.is_dir()]

    print(f"集めた {len(found)} 件 -> 並べた {placed} 件")
    print(f"1 階層の中身: ファイル {len(files)} / **ディレクトリ {len(dirs)}**")
    if dirs:
        print("**ディレクトリが混ざっている。** train.py の os.scandir が"
              "これを音声として拾う", file=sys.stderr)
        return 1
    print("採取率: " + " / ".join(f"{r}Hz×{n}" for r, n in sorted(rates.items()))
          + (f" / 不明 {unknown}" if unknown else ""))
    off = {r: n for r, n in rates.items() if r != TARGET_RATE}
    if off:
        print(f"**{TARGET_RATE}Hz 以外が混ざっている: {off}**"
              f" AddBackgroundNoise は {TARGET_RATE}Hz を前提にしている",
              file=sys.stderr)
        return 1
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
