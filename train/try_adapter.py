"""焼いた LoRA を base と並べて、口調が変わったかを目で見る。

GGUF 変換は手間がかかるので、その前にここで「そもそも効いているか」を確かめる。
学習データに無い発話で試すこと。データにある文をそのまま入れると
暗記を再生しているだけなのか汎化しているのか分からない。

使い方:
    .venv-train\\Scripts\\python.exe train\\try_adapter.py
    .venv-train\\Scripts\\python.exe train\\try_adapter.py --base-only
"""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis.persona import SYSTEM_PROMPT  # noqa: E402

# 学習データに含めていない発話。汎化を見るため。
PROMPTS = [
    "疲れたなあ",
    "そろそろ寝るよ",
    "日本で一番高い山は?",
    "1000円を4人で割ると?",
    "髪切ってきた",
    "君って何ができるの",
    "敬語じゃなくていいよ",
    "パソコンの調子が悪い",
]


def count_sentences(text: str) -> int:
    return len([s for s in text.replace("!", "。").replace("?", "。").split("。") if s.strip()])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default=str(REPO / "train" / "outputs" / "jarvis-v0"))
    parser.add_argument("--model", default="unsloth/Qwen3.5-4B")
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--max-new", type=int, default=120)
    args = parser.parse_args()

    from unsloth import FastLanguageModel

    source = args.model if args.base_only else args.adapter
    label = "base" if args.base_only else "jarvis-v0"
    print(f"読み込み: {source}\n")

    model, processor = FastLanguageModel.from_pretrained(
        model_name=source,
        max_seq_length=1024,
        load_in_4bit=True,
        dtype=None,
    )
    FastLanguageModel.for_inference(model)
    tokenizer = getattr(processor, "tokenizer", processor)

    total_sentences = 0
    for prompt in PROMPTS:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        # enable_thinking=False を必ず渡す。既定では
        #   <|im_start|>assistant\n<think>\n
        # と thinking ブロックを開いた状態で渡すため、モデルが思考を書き始めてしまう。
        # 学習データは
        #   <|im_start|>assistant\n<think>\n\n</think>\n\n{応答}
        # と閉じた形なので、ここを揃えないと学習と推論がずれる。
        # Ollama 側は think=False が同じ閉じた形を作るので整合している。
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        generated = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        # thinking ブロックが残る場合は落とす
        if "</think>" in generated:
            generated = generated.split("</think>", 1)[1].strip()
        n = count_sentences(generated)
        total_sentences += n
        print(f"[{n}文] {prompt}")
        print(f"       {generated}\n")

    print(f"=== {label}: 平均 {total_sentences / len(PROMPTS):.1f} 文 (規約は3文以内) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
