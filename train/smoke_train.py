"""学習が 8GB に収まるかを、実際に数 step 回して確かめる。

check_env.py は読み込みまでしか測っていない。勾配とオプティマイザ状態が乗ると
VRAM は大きく増えるので、ここで実測して系列長とバッチの上限を割り出す。

まだ人格データは使わない。ダミーの会話で「学習ループが回る」ことだけを確認する。
B1 のトレーサーバレットに相当し、ここで chat template や損失計算の落とし穴を
小さい構成のうちに踏み抜いておく。

使い方:
    .venv-train\\Scripts\\python.exe train\\smoke_train.py
    .venv-train\\Scripts\\python.exe train\\smoke_train.py --max-seq 2048 --batch 2
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time


def vram() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return int(out.splitlines()[0])


# 人格データの代わりに使うダミー。内容ではなく、
# chat template が通ることと VRAM が測れることだけを見る。
DUMMY = [
    ("おはよう", "おはようございます。よく眠れましたか。"),
    ("今日は疲れた", "お疲れ様です。ゆっくり休んでください。"),
    ("ありがとう", "どういたしまして。"),
    ("今日の予定は?", "本日の予定は入っておりません。"),
    ("音楽をかけて", "申し訳ありません、その機能はまだ持っておりません。"),
    ("元気?", "私は常に万全です。"),
    ("何ができるの", "時刻や天気の確認、タイマーの設定などができます。"),
    ("おやすみ", "おやすみなさい。よい夢を。"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="unsloth/Qwen3.5-4B")
    parser.add_argument("--max-seq", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()

    base = vram()
    print(f"開始時 VRAM: {base} MiB\n")

    from unsloth import FastLanguageModel

    model, processor = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq,
        load_in_4bit=True,
        dtype=None,
    )
    print(f"読み込み後: {vram()} MiB")

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    print(f"LoRA 付与後: {vram()} MiB")

    tokenizer = getattr(processor, "tokenizer", processor)

    from datasets import Dataset

    def to_text(pair: tuple[str, str]) -> str:
        # 推論時と同じ chat template を使う。ここがずれるのが最頻出の事故で、
        # 学習は通るのに推論で崩れるという分かりにくい壊れ方をする。
        return tokenizer.apply_chat_template(
            [
                {"role": "user", "content": pair[0]},
                {"role": "assistant", "content": pair[1]},
            ],
            tokenize=False,
        )

    texts = [to_text(p) for p in DUMMY]
    print(f"\n=== chat template の確認 ===\n{texts[0][:300]}\n")
    dataset = Dataset.from_dict({"text": texts})

    from transformers import TrainingArguments
    from trl import SFTTrainer

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=TrainingArguments(
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            max_steps=args.steps,
            learning_rate=2e-4,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=42,
            output_dir="train/outputs/smoke",
            report_to="none",
            fp16=False,
            bf16=True,
        ),
    )

    print(f"=== {args.steps} step 回す(seq {args.max_seq} / batch {args.batch} "
          f"/ grad_accum {args.grad_accum})===")
    before_train = vram()
    started = time.perf_counter()
    result = trainer.train()
    elapsed = time.perf_counter() - started
    peak = vram()

    import torch

    torch_peak = torch.cuda.max_memory_allocated() / 1024**2

    print(f"\n=== 実測 ===")
    print(f"  学習前 VRAM   : {before_train} MiB")
    print(f"  学習後 VRAM   : {peak} MiB (+{peak - before_train})")
    print(f"  torch のピーク : {torch_peak:.0f} MiB")
    print(f"  {args.steps} step の時間: {elapsed:.1f}s ({elapsed / args.steps:.1f}s/step)")
    print(f"  最終 loss     : {result.training_loss:.4f}")

    total = 8151
    print(f"\n=== 判定 ===")
    print(f"  空き: {total - peak} MiB / {total}")
    if peak > total - 500:
        print("  => 余裕がない。max_seq_length か batch を下げること")
    else:
        print(f"  => seq {args.max_seq} / batch {args.batch} で学習を回せる")
    return 0


if __name__ == "__main__":
    sys.exit(main())
