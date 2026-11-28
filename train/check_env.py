"""B1 の前提確認: VRAM 8GB で Qwen3.5-4B を QLoRA 4bit で読めるかを実測する。

まだ学習はしない。ここで確かめるのは次の 3 点。
  1. Unsloth が Blackwell (sm_120) で動くか
  2. 4bit 量子化したモデルが 8GB に載るか、載ったあと LoRA を付けて何 MiB 残るか
  3. vision tower を凍結して text 側だけを LoRA 対象にできるか

対話用の Ollama がモデルを常駐させたままだと VRAM が足りないので、
先にアンロードする(実測で LLM 1.5GB + Whisper 0.9GB を占めており、
空きは 748 MiB しかなかった)。

使い方:
    .venv-train\\Scripts\\python.exe train\\check_env.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request

MODEL = "unsloth/Qwen3.5-4B"
OLLAMA_HOST = "http://127.0.0.1:11434"


def vram() -> tuple[int, int]:
    """(使用中 MiB, 全体 MiB) を返す。"""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    used, total = (int(x) for x in out.split(","))
    return used, total


def unload_ollama() -> None:
    """Ollama が載せているモデルを降ろす。

    学習と対話は同居できない。8GB では両方を同時に置くと確実に足りない。
    """
    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/ps", timeout=5) as resp:
            loaded = json.load(resp).get("models", [])
    except Exception as exc:  # noqa: BLE001
        print(f"  Ollama を確認できなかった({type(exc).__name__})。起動していないなら問題ない")
        return

    for entry in loaded:
        name = entry.get("name") or entry.get("model")
        if not name:
            continue
        body = json.dumps({"model": name, "messages": [], "keep_alive": 0}).encode()
        req = urllib.request.Request(
            f"{OLLAMA_HOST}/api/chat", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            urllib.request.urlopen(req, timeout=30).read()
            print(f"  アンロード: {name}")
        except Exception as exc:  # noqa: BLE001
            print(f"  アンロード失敗 {name}: {type(exc).__name__}")
    time.sleep(3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-seq", type=int, default=1024, help="学習時の系列長")
    parser.add_argument("--keep-ollama", action="store_true", help="Ollama を降ろさない")
    args = parser.parse_args()

    print("=== VRAM の初期状態 ===")
    used, total = vram()
    print(f"  {used} / {total} MiB (空き {total - used})")

    if not args.keep_ollama:
        print("\n=== Ollama のモデルを降ろす ===")
        unload_ollama()
        used, total = vram()
        print(f"  降ろした後: {used} / {total} MiB (空き {total - used})")

    print("\n=== Unsloth と環境 ===")
    import torch

    print(f"  torch {torch.__version__} / CUDA {torch.version.cuda}")
    print(f"  {torch.cuda.get_device_name(0)} / capability {torch.cuda.get_device_capability(0)}")
    print(f"  bf16 supported: {torch.cuda.is_bf16_supported()}")

    started = time.perf_counter()
    from unsloth import FastLanguageModel

    print(f"  unsloth import: {(time.perf_counter() - started):.1f}s")

    print(f"\n=== {args.model} を 4bit で読み込む ===")
    before, _ = vram()
    started = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq,
        load_in_4bit=True,
        dtype=None,
    )
    load_s = time.perf_counter() - started
    after_load, total = vram()
    print(f"  読み込み {load_s:.1f}s / VRAM {after_load} MiB (+{after_load - before})")

    # Qwen3.5-4B はマルチモーダルなので、返るのは tokenizer ではなく
    # Qwen3VLProcessor。len() を持たないため中の tokenizer を掘る。
    inner = getattr(tokenizer, "tokenizer", tokenizer)
    print(f"  返り値の型 {type(tokenizer).__name__} / 語彙数 {len(inner):,}")

    print("\n=== LoRA を付ける(text 側のみ、vision は凍結)===")
    before_lora, _ = vram()
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        # vision tower を対象に含めない。音声アシスタントでは画像を扱わないので、
        # 学習パラメータもオプティマイザ状態も無駄になる。
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    after_lora, total = vram()
    print(f"  VRAM {after_lora} MiB (+{after_lora - before_lora})")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    allp = sum(p.numel() for p in model.parameters())
    print(f"  学習対象 {trainable:,} / 全体 {allp:,} ({trainable / allp * 100:.3f}%)")

    print("\n=== 判定 ===")
    free = total - after_lora
    print(f"  読み込み後の空き: {free} MiB / {total}")
    if free < 1500:
        print("  => 余裕が乏しい。max_seq_length を下げるか、batch を 1 に固定すること")
    else:
        print("  => 学習を回す余地がある。次は 1 step だけ流して勾配計算の VRAM を測る")
    print("\n注: ここまでは読み込みのみ。実際の学習は勾配とオプティマイザ状態でさらに増える")
    return 0


if __name__ == "__main__":
    sys.exit(main())
