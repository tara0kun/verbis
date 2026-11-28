"""学習の**途中の実数**を出す。再現率と偽陽性の対で曲線を見る。

なぜ要るのか
------------
`openwakeword.train` を `--train_model` で回すと、最後に 1 行だけ

    Final Model Accuracy: 0.27 / Final Model Recall: 0.0 /
    Final Model False Positives per Hour: 0.0

が出る。**これだけでは曲線のどこにいるのか分からない。** 実際に
2026-10-21、この 1 行を見て 4 回「データが足りない」と判断し、
正例を 7 倍・一般負例を 2000 時間・検証データを 10.7 時間に増やしたが
どれも Recall 0% のままだった。**増やす側ではなかった。**

内側ではこうなっている(train.py を読んで確かめた):

1. `auto_train` は学習を 3 周し、**偽陽性が目標を超えていたら負例の重みを
   2 倍にして** 次の周に入る(291・311 行)。目標に届かないと
   200 -> 400 -> 800 と膨らみ、正例を押し潰す
2. 最後に「**精度が上位 10% かつ 再現率が上位 10% かつ 偽陽性が下位 10%**」を
   同時に満たすチェックポイントだけを平均する(334-338 行)
3. **1 つも満たさなければ `self.model`**、つまり潰れた最終状態がそのまま
   書き出される(341 行)

つまり「Recall 0%」は**学習できなかった**のか**選べなかった**のかを
区別しない。区別するには `self.history` を見るしかない。そこには
検証点ごとの `val_accuracy` / `val_recall` / `val_fp_per_hr` が入っている。

**一度でも再現率が立っていたなら、弁別はできていて選び方の問題。**
最後まで立たないなら、この素材でこの語は学習できない。
その判断をするための道具である。

使い方
------
    python scripts/wake_curve.py --config data/wake/verbis.wsl.yaml

学習をもう一度回すので時間がかかる(実測 5 分程度)。
**モデルは書き出さない。** 数字を見るためだけに回す。
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np
import torch
import yaml

from openwakeword.data import mmap_batch_generator
from openwakeword.train import Model
from openwakeword.utils import AudioFeatures


def reshape_to_16(x, n: int = 16):
    """train.py の 821 行と同じ。窓数を 16 に畳み直す。"""
    if n > x.shape[1] or n < x.shape[1]:
        x = np.vstack(x)
        return np.array([x[i:i + n, :] for i in range(0, x.shape[0] - n, n)])
    return x


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=0,
                        help="0 で設定の値を使う")
    parser.add_argument("--export", action="store_true",
                        help="**曲線から1点選んで書き出す。**"
                             "既定の合成は条件を同時に満たす点が無いと"
                             "潰れた最終状態を出すので、ここで選ぶ")
    parser.add_argument("--max-fp", type=float, default=4.0,
                        help="書き出す点の偽陽性の上限(回/時)。"
                             "この中で再現率が最大の点を選ぶ")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s",
                        stream=sys.stdout, force=True)
    config = yaml.load(open(args.config, encoding="utf-8"), yaml.FullLoader)
    save_dir = f"{config['output_dir']}/{config['model_name']}"

    # **形は実データから取る。ヘルパーを信じない。**
    # train.py は
    #   input_shape = F.get_embedding_shape(config["total_length"]//16000)
    # で形を決めるが、`get_embedding_shape` は**秒**を取り、
    # 1 秒 -> (3, 96) / 2 秒 -> (16, 96) を返す(実測 2026-10-21)。
    # `total_length: 16000` なら 1 秒なので (3, 96) になるのに、
    # `compute_features_from_generator` が書いた実データは (N, 16, 96) で、
    # **openWakeWord の中で食い違っている。**
    # ずれたまま回すと `mat1 and mat2 shapes cannot be multiplied
    # (1024x1536 and 288x128)` で落ちる。
    # ここは曲線を見るのが目的なので、逆算せず**書かれた形に合わせる。**
    # (ついでに分かったこと: 16 窓は約 2 秒ぶんの文脈で、
    #  「ヴェルビス」の実測 0.86 秒に対し窓の半分以上が余白である)
    sample = np.load(f"{save_dir}/positive_features_train.npy", mmap_mode="r")
    shape = (sample.shape[1], sample.shape[2])
    helper = AudioFeatures(device="cpu").get_embedding_shape(
        config["total_length"] // 16000)
    # **一致しているときに「食い違っている」と書かない。**
    # total_length を 32000 に直したら一致したのに、文面が決め打ちで
    # 食い違いを報告し続けていた。**報告が事実を追わないと信用を失う。**
    agree = tuple(helper) == tuple(shape)
    print(f"窓の形 {shape}（実データから取得。ヘルパーは {helper}"
          + ("で一致）" if agree else "を返すが食い違っている）"), flush=True)

    files = dict(config["feature_data_files"])
    transforms = {key: reshape_to_16 for key in files}
    labels = {}
    for key in ["positive"] + list(files) + ["adversarial_negative"]:
        labels[key] = (lambda x: [1 for _ in x]) if key == "positive" \
            else (lambda x: [0 for _ in x])
    files["positive"] = f"{save_dir}/positive_features_train.npy"
    files["adversarial_negative"] = f"{save_dir}/negative_features_train.npy"

    missing = [k for k in files if k not in config["batch_n_per_class"]]
    if missing:
        print(f"**batch_n_per_class に無いクラス: {missing}。読まれない**",
              file=sys.stderr)
        return 1

    batches = mmap_batch_generator(
        files, n_per_class=config["batch_n_per_class"],
        data_transform_funcs=transforms, label_transform_funcs=labels)

    class Iter(torch.utils.data.IterableDataset):
        def __init__(self, gen) -> None:
            self.gen = gen

        def __iter__(self):
            return self.gen

    train = torch.utils.data.DataLoader(
        Iter(batches), batch_size=None, num_workers=0)

    x_pos = np.load(f"{save_dir}/positive_features_test.npy")
    x_neg = np.load(f"{save_dir}/negative_features_test.npy")
    x_val = np.vstack((x_pos, x_neg)).astype(np.float32)
    y_val = np.array([1] * len(x_pos) + [0] * len(x_neg))
    val = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=len(y_val))

    fp = np.load(config["false_positive_validation_data_path"])
    fp = np.array([fp[i:i + shape[0]]
                   for i in range(0, fp.shape[0] - shape[0], 1)])
    hours = fp.shape[0] * 0.08 / 3600
    fp_val = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(fp.astype(np.float32)),
            torch.zeros(fp.shape[0])),
        batch_size=min(8192, fp.shape[0]))

    print(f"正例 {x_pos.shape[0]} / 負例 {x_neg.shape[0]} / "
          f"偽陽性の検証 {hours:.1f} 時間", flush=True)

    oww = Model(n_classes=1, input_shape=shape,
                model_type=config["model_type"],
                layer_dim=config["layer_size"],
                seconds_per_example=1280 * shape[0] / 16000)
    steps = args.steps or config["steps"]
    oww.auto_train(X_train=train, X_val=val, false_positive_val_data=fp_val,
                   steps=steps,
                   max_negative_weight=config["max_negative_weight"],
                   target_fp_per_hour=config[
                       "target_false_positives_per_hour"])

    # **ここが目的。** 検証点ごとの実数を全部出す。
    history = oww.history
    recalls = history.get("val_recall") or []
    fps = history.get("val_fp_per_hr") or []
    accs = history.get("val_accuracy") or []
    print()
    print(f"=== 検証点 {len(recalls)} 件の実数 ===")
    for i, (r, f_, a) in enumerate(zip(recalls, fps, accs)):
        print(f"  {i:>3}: 再現率 {float(r):6.1%} / 偽陽性 {float(f_):8.1f} 回/時"
              f" / 精度 {float(a):6.1%}")
    if recalls:
        best = int(np.argmax([float(r) for r in recalls]))
        print()
        print(f"**再現率が最大の検証点 {best}**: "
              f"再現率 {float(recalls[best]):.1%} / "
              f"偽陽性 {float(fps[best]):.1f} 回/時")
        print("**一度でも再現率が立っていれば弁別はできており、選び方の問題。**"
              " 最後まで立たないなら、この素材でこの語は学習できない")
    else:
        print("**履歴が空。** 検証が一度も走っていない")
        return 1

    if not args.export:
        return 0

    # --- 1 点を選んで書き出す -------------------------------------------
    # 既定の合成は「精度が上位 10% かつ 再現率が上位 10% かつ 偽陽性が
    # 下位 10%」を**同時に**満たす点だけを平均し、無ければ潰れた最終状態を
    # 出す(train.py 334-341 行)。実測ではその条件を満たす点が無く、
    # 再現率 73% の点が捨てられていた。だからここで選ぶ。
    scores = oww.best_model_scores
    models = oww.best_models
    print()
    print(f"保存されているチェックポイント {len(models)} 件 "
          f"/ 採点 {len(scores)} 件")
    if not models or len(models) != len(scores):
        print("**チェックポイントと採点の数が合わない。選べない**",
              file=sys.stderr)
        return 1

    ok = [i for i, s in enumerate(scores)
          if float(s["val_fp_per_hr"]) <= args.max_fp]
    if not ok:
        best_fp = min(float(s["val_fp_per_hr"]) for s in scores)
        print(f"**偽陽性 {args.max_fp} 回/時 以下の点が無い**"
              f"（最小 {best_fp:.1f} 回/時）。--max-fp を上げる",
              file=sys.stderr)
        return 1
    pick = max(ok, key=lambda i: float(scores[i]["val_recall"]))
    chosen = scores[pick]
    print(f"**選んだ点 {pick}**: 再現率 {float(chosen['val_recall']):.1%}"
          f" / 偽陽性 {float(chosen['val_fp_per_hr']):.1f} 回/時"
          f" / 精度 {float(chosen['val_accuracy']):.1%}"
          f"（学習ステップ {chosen.get('training_step_ndx')}）")

    # **eval にしてから書き出す。** 既定の経路は training mode のまま
    # 書き出していて、torch が「推論時の挙動が変わりうる」と警告していた。
    model = models[pick]
    model.eval()
    oww.export_model(model=model, model_name=config["model_name"],
                     output_dir=config["output_dir"])
    print(f"-> {config['output_dir']}/{config['model_name']}.onnx")
    print("**この数字は合成音のもの。** 実マイクで測り直すまで"
          "採用の判断に使わない")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
