"""system prompt / tool description の言語 / think の組み合わせが tool calling に与える影響を総当たりで測る。

B0 で「音声前提の厳格な応答スタイル指示が tool calling を抑制する」ことを発見した際の再現スクリプト。
発見の詳細は docs/b0-findings.md を参照。

ツールを追加したときや、fine-tune 後のモデルを評価するときに再実行して、
「人格を強めた結果ツールを呼ばなくなる」劣化を検知するのに使う。

使い方:
    python bench/tool_config_matrix.py --model qwen3.5:4b
    python bench/tool_config_matrix.py --model my-jarvis --runs 3
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import pathlib
import sys

import ollama

# TODO(A2): jarvis.tools.TOOLS を import して実ツール定義で回すようにする。
# B0 時点では jarvis パッケージが未完成なため、最小のツール定義を自前で持つ。
TOOLS_JA = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "現在の日付と時刻を取得する。ユーザーが今の時刻や日付を尋ねたときに使う。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "指定した場所の天気を取得する。ユーザーが天気を尋ねたときに使う。",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string", "description": "場所の名前"}},
                "required": ["location"],
            },
        },
    },
]

TOOLS_EN = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current date and time. Use when the user asks what time or date it is.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a location. Use when the user asks about weather.",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string", "description": "Location name"}},
                "required": ["location"],
            },
        },
    },
]

_VOICE_RULES = (
    "あなたは Jarvis という名の日本語の執事型アシスタントです。"
    "落ち着いて有能、簡潔に話します。応答は必ず1〜3文に収めてください。"
    "箇条書き、markdown記法、記号の羅列は使いません。音声で読み上げられる文章のみを返します。"
)
_TOOL_DIRECTIVE = (
    "時刻や天気など、自分の知識では正確に答えられないことは、必ず提供されたツールを呼び出して調べてください。"
)

SYSTEM_VARIANTS: dict[str, str | None] = {
    "strict": _VOICE_RULES,
    "minimal": "あなたは Jarvis という名の日本語の執事型アシスタントです。簡潔に話します。",
    # 採用構成。_VOICE_RULES 単体では tool calling が 1/3 まで落ちるのを、この一文が 3/3 に戻す。
    "toolhint": _VOICE_RULES + _TOOL_DIRECTIVE,
    "none": None,
}

# (発話, 期待されるツール名 or None)。None は「呼んではいけない」ケース。
UTTERANCES: list[tuple[str, str | None]] = [
    ("今何時?", "get_current_time"),
    ("今の時刻を教えて", "get_current_time"),
    ("東京の天気は?", "get_weather"),
    ("明日の大阪の天気を知りたい", "get_weather"),
    ("タイマーって便利だよね", None),
    ("天気の話はもういいや", None),
]


def probe(
    client: ollama.Client,
    model: str,
    system: str | None,
    tools: list[dict],
    think: bool,
    user: str,
) -> str | None:
    """1 発話を投げ、呼ばれたツール名を返す。呼ばれなければ None。"""
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    resp = client.chat(
        model=model,
        messages=messages,
        tools=tools,
        think=think,
        options={"temperature": 0, "num_predict": 200},
        keep_alive="30m",
    )
    calls = resp["message"].get("tool_calls")
    return calls[0]["function"]["name"] if calls else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--runs", type=int, default=1, help="各セルの試行回数")
    parser.add_argument("--out", default=None, help="結果CSVの保存先")
    args = parser.parse_args(argv)

    client = ollama.Client()
    tool_variants = {"ja": TOOLS_JA, "en": TOOLS_EN}
    rows: list[dict] = []

    print(f"model={args.model} runs={args.runs} temperature=0\n")
    header = f"{'system':<10} {'tools':<6} {'think':<6} {'正解':<8} 誤りの内訳"
    print(header)
    print("-" * len(header))

    for sname, tname, think in itertools.product(SYSTEM_VARIANTS, tool_variants, (False, True)):
        hits = 0
        total = 0
        misses: list[str] = []
        for utt, expected in UTTERANCES:
            for _ in range(args.runs):
                got = probe(client, args.model, SYSTEM_VARIANTS[sname], tool_variants[tname], think, utt)
                total += 1
                if got == expected:
                    hits += 1
                else:
                    kind = "誤起動" if expected is None else ("未起動" if got is None else "誤選択")
                    misses.append(f"{utt[:8]}={kind}")
                rows.append({
                    "model": args.model,
                    "system": sname,
                    "tools_lang": tname,
                    "think": think,
                    "utterance": utt,
                    "expected": expected or "",
                    "got": got or "",
                    "ok": got == expected,
                })
        uniq = sorted(set(misses))
        print(f"{sname:<10} {tname:<6} {str(think):<6} {f'{hits}/{total}':<8} {', '.join(uniq[:4])}")

    out = args.out or str(
        pathlib.Path(__file__).parent
        / "results"
        / f"toolmatrix_{args.model.replace(':', '-')}_{dt.datetime.now():%Y%m%d-%H%M%S}.csv"
    )
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n保存: {out}")

    best = {}
    for row in rows:
        key = (row["system"], row["tools_lang"], row["think"])
        best.setdefault(key, [0, 0])
        best[key][0] += int(row["ok"])
        best[key][1] += 1
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0] / kv[1][1])
    print("\n上位構成:")
    for (sname, tname, think), (hit, tot) in ranked[:4]:
        print(f"  {hit}/{tot}  system={sname:<9} tools={tname} think={think}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
