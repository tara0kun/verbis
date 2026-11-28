"""openWakeWord の学習を回す入口。**壊れた特徴量で学習させない。**

二つのことをする。

1. `torchaudio.load` を soundfile に差し替える
---------------------------------------------
torchaudio 2.11 の `load` は中身が `load_with_torchcodec` になり、
torchcodec が無いと `ImportError` で落ちる。torchcodec は ffmpeg の
共有ライブラリを要求し、入れるには apt(sudo) が必要で、**この環境に
sudo 対話が無い。**

一方こちらが読む wav は `scripts/make_wake_positives.py` /
`make_wake_negatives.py` が書いた 16kHz モノラルの PCM だけである。
soundfile は既に入っていてこれを読める。**音の内容は変えない** —
読み方だけを変える。戻す形も `torchaudio.load` と同じ
`(Tensor[channel, time] の float32、採取率)` にする。ここを間違えると
`data.augment_clips` が無言で変な音を増強する。

2. 特徴量が本物かを確かめる
---------------------------
**これが無いと「無音で学習したモデル」が正常終了として出てくる。**
実際に踏んだ: train.py が特徴量を飛ばす条件は

    if not os.path.exists(.../"positive_features_train.npy") or args.overwrite:

で、**4 つのうち 1 つ目の存在しか見ていない。** しかも
`compute_features_from_generator` は配列を先に確保してから埋めるので、
途中で落ちると**全部ゼロの .npy** が残る。次の実行はそれを「もうある」と
判断して 4 つ全部を飛ばし、学習は何も言わずに通る。

だから入口で見る: 4 つ揃っているか / 行が全部ゼロでないか。
**足りなければ落とす。** 黙って進むとモデルの数字が意味を失う。
直し方は `--overwrite` を付けるか、壊れた .npy を消すこと。

なぜ runpy なのか
-----------------
`openwakeword.train` は関数ではなくモジュール直下に処理が書かれている
(`if __name__ == "__main__"` の中ではなくトップレベル)。import しただけで
走ってしまうので、**差し替えを先に済ませてから** `run_name="__main__"` で
起こす。
"""

from __future__ import annotations

import logging
import pathlib
import runpy
import sys

import numpy as np
import yaml

# **soundfile / torch / torchaudio は関数の中で読む。**
# 学習は WSL 側の venv で回すので、Windows 側には入っていない。
# ここで読むと**試験がまるごと飛ばされる**(2026-10-25 に実際に飛ばされ、
# 差し替えの試験が 1 件も走っていなかった)。飛ばされる試験は
# 壊れても気づかせてくれない。

#: train.py が書く特徴量の名前。**4 つ揃って初めて学習できる。**
FEATURE_FILES: tuple[str, ...] = (
    "positive_features_train.npy", "negative_features_train.npy",
    "positive_features_test.npy", "negative_features_test.npy")


def check_batch_classes(config: dict) -> list[str]:
    """`feature_data_files` の各クラスが `batch_n_per_class` にあるか。

    **無いと黙って使われない。** `data.mmap_batch_generator` は

        if not self.n_per_class:   # 空のときだけ自動計算
            ...
        def __next__(self):
            for label, n in self.n_per_class.items():   # ここを回す

という作りで、`batch_n_per_class` を 1 つでも書いていると自動計算が
走らず、**`n_per_class` に無いクラスは一度も読まれない。**
17 GB の負例を足して書き忘れても、**学習は何も言わずに正常終了する。**

`positive` と `adversarial_negative` は train.py が後から足すので、
設定に書いていなくてもよい(むしろ書くのが前提)。ここで見るのは
**利用者が足した分**だけ。
    """
    extra = [str(k) for k in (config.get("feature_data_files") or {})]
    have = set(str(k) for k in (config.get("batch_n_per_class") or {}))
    return [k for k in extra if k not in have]


def load(path, *args, **kwargs):
    """`torchaudio.load` の代わり。soundfile で読む。

    `frame_offset` / `num_frames` / `normalize` / `channels_first` は
    openWakeWord が使っていないので受け取らない。**黙って無視すると
    気づけないので、渡されたら落とす。**
    """
    if args or kwargs:
        raise TypeError(
            f"この差し替えは追加の引数を扱わない: args={args} kwargs={kwargs}")
    import soundfile as sf
    import torch

    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    # soundfile は (time, channel)、torchaudio は (channel, time)
    return torch.from_numpy(np.ascontiguousarray(data.T)), rate


def inspect_features(save_dir: pathlib.Path) -> list[str]:
    """特徴量の不具合を並べて返す。空なら問題なし。

    **全部ゼロの行を数える。** 一部ゼロは増強の端数でありうるが、
    全行ゼロは「確保しただけで埋まっていない」ことを意味する。
    """
    problems: list[str] = []
    for name in FEATURE_FILES:
        path = save_dir / name
        if not path.exists():
            problems.append(f"{name}: 無い")
            continue
        try:
            data = np.load(path, mmap_mode="r")
        except Exception as exc:          # noqa: BLE001
            problems.append(f"{name}: 読めない ({type(exc).__name__}: {exc})")
            continue
        if data.ndim != 3 or data.shape[0] == 0:
            problems.append(f"{name}: 形が {data.shape}")
            continue
        flat = np.asarray(data).reshape(data.shape[0], -1)
        zeros = int((flat == 0).all(axis=1).sum())
        if zeros == data.shape[0]:
            problems.append(f"{name}: 全 {data.shape[0]} 行がゼロ"
                            f"（確保しただけで埋まっていない）")
        elif zeros:
            problems.append(f"{name}: {zeros}/{data.shape[0]} 行がゼロ")
        else:
            print(f"  {name}: {data.shape} ゼロ行なし", flush=True)
    return problems


def config_of(argv: list[str]) -> dict | None:
    """引数の `--training_config` を読む。無ければ None。"""
    for i, arg in enumerate(argv):
        if arg == "--training_config" and i + 1 < len(argv):
            raw = yaml.load(pathlib.Path(argv[i + 1]).read_text(
                encoding="utf-8"), yaml.FullLoader)
            return raw if isinstance(raw, dict) else None
    return None


def save_dir_of(argv: list[str]) -> pathlib.Path | None:
    """設定から特徴量の置き場所を読む。train.py と同じ組み立て方にする。"""
    config = config_of(argv)
    if config is None:
        return None
    return pathlib.Path(config["output_dir"]) / config["model_name"]


#: 偽陽性の検証を 1 バッチあたり何件までに割るか。
#: 1 件の活性値は 16 窓 x 128 x 2 方向 x 2 層 x 4 バイト = 約 32 KB なので、
#: 8192 件で約 320 MB。8 GiB の GPU に収まる。
VAL_BATCH_CAP: int = 8192

#: この件数を超えるバッチだけを割る。**選り分けの根拠**:
#: train.py が作る DataLoader は 3 つで、件数は実測で
#:   X_train    … batch_size=None(生成器)         -> 触らない
#:   X_val      … 正例 758 + 負例 1665 = 2423     -> 触らない
#:   X_val_fp   … 公式の検証 481329 窓            -> これだけ割る
#: 10 万を境にすれば X_val と混ざらない。
CAP_OVER: int = 100000


def cap_fp_validation_batches(loader_cls: type | None = None) -> None:
    """**偽陽性の検証だけ**バッチを割る。openWakeWord の不具合を回避する。

    `train.py` 872 行は

        batch_size=len(X_val_fp_labels)

    と**検証データ 48 万窓を 1 バッチ**で渡す。`model_type: rnn`
    (双方向 LSTM 2 層) だと活性値が **62 GiB** になり、8 GiB の GPU では
    落ちる(2026-10-25 に実測。`torch.OutOfMemoryError: Tried to allocate
    62.01 GiB`)。

    **偽陽性側のループは合算している**(517-521 行の `val_fp += ...`)ので
    割っても結果は変わらない。

    **もう一方の検証(X_val)は割ってはいけない。** 543-553 行は毎バッチで
    `val_recall` を上書きし、ループを抜けた後に最後の値だけを記録する。
    割ると「最後のバッチだけの成績」が静かに記録される。だから
    `CAP_OVER` で件数を見て選り分ける。

    **検証データを小さくするのでは駄目。** 偽陽性/時 の分母は
    269 行で `val_set_hrs = 11.3` とハードコードされており、
    データを減らすと数字が実態と合わなくなる。
    """
    if loader_cls is None:
        import torch.utils.data as tud
        loader_cls = tud.DataLoader

    original = loader_cls.__init__

    def patched(self, dataset, *args, **kwargs):
        size = kwargs.get("batch_size")
        if isinstance(size, int) and size > CAP_OVER:
            print(f"偽陽性の検証を {size} 件 1 バッチ -> "
                  f"{VAL_BATCH_CAP} 件ずつに割った"
                  f"（rnn では 1 バッチが 62 GiB になる）", flush=True)
            kwargs["batch_size"] = VAL_BATCH_CAP
        return original(self, dataset, *args, **kwargs)

    loader_cls.__init__ = patched


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    save_dir = save_dir_of(argv)

    # **ログを出す。これが無いと何も見えない。**
    # openWakeWord は `import logging` だけで `basicConfig` を呼ばないので、
    # 根のロガーに掴み手が無く `logging.info` は全部捨てられる。そこに
    # 出ていたのは学習の実数そのものだった:
    #   「Starting training sequence 2/3」(再学習に入ったか)
    #   「Increasing weight on negative examples...」(負例の重みが倍になった)
    #   「Best model from training step N ... has recall of R and
    #     false positive rate of F」(選ばれた重みの実数)
    # **これを見ずに 4 回測り、毎回「Recall 0%」だけを見ていた。**
    # 曲線のどこにいるのかが分からないまま、データを増やす側を 4 回試した。
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s",
        stream=sys.stdout, force=True)

    import torch
    import torchaudio

    torchaudio.load = load
    cap_fp_validation_batches()
    print(f"torchaudio.load を soundfile で差し替えた "
          f"(torchaudio {torchaudio.__version__} / torch {torch.__version__} / "
          f"cuda={torch.cuda.is_available()})", flush=True)

    # **学習の前に見る。** ゼロの特徴量で学習すると、何も言わずに
    # 「無音を覚えたモデル」が出てくる。
    if "--train_model" in argv and save_dir is not None:
        config = config_of(argv) or {}
        missing = check_batch_classes(config)
        if missing:
            print("**`batch_n_per_class` に無いクラスがある。学習しない。**",
                  file=sys.stderr)
            for key in missing:
                print(f"  - {key}: feature_data_files にあるが"
                      f" batch_n_per_class に無い。**一度も読まれない**",
                      file=sys.stderr)
            return 1
        extra = list((config.get("feature_data_files") or {}))
        if extra:
            counts = config.get("batch_n_per_class") or {}
            print("足した負例のクラス: "
                  + " / ".join(f"{k}={counts.get(k)}" for k in extra),
                  flush=True)
        print(f"特徴量を確かめる: {save_dir}", flush=True)
        problems = inspect_features(save_dir)
        if problems:
            print("**特徴量が使える状態ではない。学習しない。**",
                  file=sys.stderr)
            for line in problems:
                print(f"  - {line}", file=sys.stderr)
            print("直し方: --augment_clips --overwrite を回す"
                  "（壊れた .npy は消してよい）", file=sys.stderr)
            return 1

    sys.argv = [sys.argv[0], *argv]
    runpy.run_module("openwakeword.train", run_name="__main__")

    # **増強の後にも見る。** train.py は 1 つ目の .npy があるだけで
    # 4 つ全部を飛ばすので、「通った」が「出来た」とは限らない。
    if "--augment_clips" in argv and save_dir is not None:
        print(f"増強の後の特徴量: {save_dir}", flush=True)
        problems = inspect_features(save_dir)
        if problems:
            print("**増強は終わったが特徴量が揃っていない。**",
                  file=sys.stderr)
            for line in problems:
                print(f"  - {line}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
