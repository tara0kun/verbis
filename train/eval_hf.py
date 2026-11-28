"""transformers 経由で golden set を流す。base と LoRA を同一条件で比べるための評価。

訂正: 下記の「vision の重みが無い」という原因の見立ては誤りだった
(docs/b1-training-environment.md で REFUTED と判定済み)。当時の記録として残す。

なぜ Ollama を使わないか
------------------------
本来は `eval/harness.py`(Ollama 経由)で測りたい。しかし焼いた LoRA を
Ollama に載せる経路が塞がっている。

- `unsloth/Qwen3.5-4B` は config で `Qwen3_5ForConditionalGeneration` と
  `vision_config` を宣言しているのに、safetensors に vision の重みが 1 つも無い
  (base 側からしてそうなっている)
- Ollama の変換器はこの config を見て CLIP を読もうとし、
  `Failed to load CLIP model` で llama-server が落ちる
- config をテキスト専用(`Qwen3_5ForCausalLM`)に書き換えると、
  今度は `unsupported architecture` で変換器に弾かれる

したがって当面は transformers 側で測る。**base も同じ経路で測ることが重要**で、
量子化もサンプリング実装も揃えないと LoRA の効果を分離できない。

出力する CSV は `eval/harness.py` と同じ列にしてあるので、
`eval/compare.py` でそのまま比較できる。

使い方:
    .venv-train\\Scripts\\python.exe train\\eval_hf.py --model base
    .venv-train\\Scripts\\python.exe train\\eval_hf.py --model train/outputs/jarvis-v0 --label jarvis-v0
    python eval/compare.py eval/results/hf-base_*.csv eval/results/hf-jarvis-v0_*.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import pathlib
import re
import sys
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

from jarvis.persona import PERSONA_VERSION, SYSTEM_PROMPT  # noqa: E402
from jarvis.tools import TOOLS, call_tool, reset_memory  # noqa: E402
from jarvis import memory  # noqa: E402

# 記憶も明示的に揮発させる。既定は `:memory:` なので今は不要だが、
# 既定が変わった瞬間に**評価を1回流すだけで本人の記憶が全部消える**。
# 取り返しがつかない事故なので、既定に頼らずここで固定する。
memory.set_db_path(":memory:")
from test_style import check_expectations, check_style  # noqa: E402

BASE_MODEL = "unsloth/Qwen3.5-4B"

# chat template が描画する呼び出し形式(実測):
#   <tool_call>
#   <function=get_weather>
#   <parameter=location>
#   札幌
#   </parameter>
#   </function>
#   </tool_call>
_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNC_NAME = re.compile(r"<function=([^>\s]+)>")
_PARAM = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def parse_tool_calls(text: str) -> list[tuple[str, dict[str, str]]]:
    """生成テキストからツール呼び出しを取り出す。"""
    calls: list[tuple[str, dict[str, str]]] = []
    for block in _TOOL_CALL.findall(text):
        name_match = _FUNC_NAME.search(block)
        if not name_match:
            continue
        args = {k: v for k, v in _PARAM.findall(block)}
        calls.append((name_match.group(1), args))
    return calls


def strip_control(text: str) -> str:
    """思考ブロックとツール呼び出しを落として、読み上げ対象の本文だけにする。"""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = _TOOL_CALL.sub("", text)
    return text.strip()


def render(tokenizer, messages: list[dict], tools: list[dict] | None) -> str:
    """推論用のプロンプトを描画する。

    `enable_thinking=False` は必須。既定では `<think>` を開いたまま渡すため、
    閉じた形で学習したデータとずれてモデルが思考を書き出す(B1 で実測)。
    """
    return tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,  # greedy。評価の再現性のため
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="base", help="base か、アダプタのディレクトリ")
    parser.add_argument("--label", default=None, help="結果ファイル名に使う名前")
    parser.add_argument("--golden", default=str(REPO / "eval" / "golden_set.jsonl"))
    parser.add_argument("--out-dir", default=str(REPO / "eval" / "results"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new", type=int, default=200)
    parser.add_argument("--max-seq", type=int, default=2048)
    args = parser.parse_args(argv)

    source = BASE_MODEL if args.model == "base" else args.model
    label = args.label or ("base" if args.model == "base" else pathlib.Path(args.model).name)

    cases = [
        json.loads(line)
        for line in pathlib.Path(args.golden).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        cases = cases[: args.limit]

    from unsloth import FastLanguageModel

    print(f"読み込み: {source}")
    started = time.perf_counter()
    model, processor = FastLanguageModel.from_pretrained(
        model_name=source, max_seq_length=args.max_seq, load_in_4bit=True, dtype=None
    )
    FastLanguageModel.for_inference(model)
    tokenizer = getattr(processor, "tokenizer", processor)
    print(f"  {time.perf_counter() - started:.0f}s\n")

    rows: list[dict] = []
    for i, case in enumerate(cases, 1):
        # 記憶はケース間で持ち越さない。持ち越すと実行順で結果が変わる。
        reset_memory()
        expect = case.get("expect", {})
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": case["user"]},
        ]

        t0 = time.perf_counter()
        raw = generate(model, tokenizer, render(tokenizer, messages, TOOLS), args.max_new)
        calls = parse_tool_calls(raw)
        turns = 1
        tool_error = ""

        if calls:
            name, args_map = calls[0]
            try:
                result = call_tool(name, args_map)
            except Exception as exc:  # noqa: BLE001
                result = f"ツール実行に失敗した: {type(exc).__name__}"
                tool_error = f"{type(exc).__name__}: {exc}"
            messages.append(
                {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": name, "arguments": args_map}}
                ]}
            )
            messages.append({"role": "tool", "tool_name": name, "content": str(result)})
            raw = generate(model, tokenizer, render(tokenizer, messages, TOOLS), args.max_new)
            turns = 2

        wall_ms = (time.perf_counter() - t0) * 1000
        response = strip_control(raw)
        # **呼ばれた道具の集合で見る。** eval/harness.py と規則を揃えるため。
        # 以前は `calls[0][0]`(先頭だけ)を見ていて、2 つ以上呼んだときに
        # harness と判定が割れる状態だった。実データ 2,328 回では
        # 複数呼びが 0 回で一度も発火していないが、規則が違うこと自体が危ない。
        called_set = {c[0] for c in calls}
        called = "|".join(sorted(called_set))
        expected_tool = expect.get("tool") or ""

        # `or 3` にするのは harness と揃えるため。`.get(..., 3)` だと
        # max_sentences が 0 や None のときに両者で挙動が変わる。
        style = check_style(response, max_sentences=int(expect.get("max_sentences") or 3))
        inc_ok, exc_ok, exp_violations = check_expectations(
            response, expect.get("must_include", []), expect.get("must_not_include", [])
        )
        tool_match = (called_set == {expected_tool}) if expected_tool else not called_set
        passed = tool_match and style.ok and inc_ok and exc_ok

        rows.append({
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "model": label,
            "id": case["id"],
            "category": case["category"],
            "user": case["user"],
            "response": response,
            "tool_called": called,
            "expected_tool": expected_tool,
            "tool_match": tool_match,
            "sentences": style.sentences,
            "style_ok": style.ok,
            "violations": " / ".join([*style.violations, *exp_violations]),
            "must_include_ok": inc_ok,
            "must_not_include_ok": exc_ok,
            "passed": passed,
            "turns": turns,
            "wall_ms": round(wall_ms),
            "tool_error": tool_error,
            "error": "",
        })
        mark = "ok" if passed else "NG"
        print(f"[{i:3d}/{len(cases)}] {mark}  {case['id']:<5} {case['category']:<14} "
              f"{response[:44]}")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = out_dir / f"hf-{label}_{stamp}.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 集計
    by_cat: dict[str, list[int]] = {}
    for row in rows:
        acc = by_cat.setdefault(row["category"], [0, 0, 0, 0])
        acc[3] += 1
        acc[0] += int(row["tool_match"])
        acc[1] += int(row["style_ok"])
        acc[2] += int(row["passed"])

    print(f"\n{label}  backend=transformers  4bit  greedy  persona={PERSONA_VERSION}")
    print(f"{'category':<16}{'n':>4}{'tool一致':>12}{'style合格':>12}{'総合合格':>12}{'平均文数':>10}")
    print("-" * 66)
    for cat in sorted(by_cat):
        tm, so, ps, n = by_cat[cat]
        sent = sum(r["sentences"] for r in rows if r["category"] == cat) / n
        print(f"{cat:<16}{n:>4}{f'{tm}/{n}':>12}{f'{so}/{n}':>12}{f'{ps}/{n}':>12}{sent:>10.1f}")
    n = len(rows)
    tm = sum(r["tool_match"] for r in rows)
    so = sum(r["style_ok"] for r in rows)
    ps = sum(r["passed"] for r in rows)
    sent = sum(r["sentences"] for r in rows) / n
    print("-" * 66)
    print(f"{'ALL':<16}{n:>4}{f'{tm}/{n}':>12}{f'{so}/{n}':>12}{f'{ps}/{n}':>12}{sent:>10.1f}")
    print(f"\nCSV: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
