"""実際の jarvis.persona.SYSTEM_PROMPT で tool calling が発火するかを検証する。

B0 の実測(docs/b0-findings.md 第4節)で、音声前提の厳格な応答スタイル指示が
tool calling を抑制することが分かっている。persona.py はその厳格な規則を全部持つため、
「ツールを呼べ」の明示指示が無いと未起動に倒れる疑いがある。

推測で system prompt をいじる前に、実物で測るためのスクリプト。
候補となる補強文を差し替えながら発火率を比較する。

使い方:
    python bench/persona_tool_check.py --model qwen3.5:4b
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import ollama  # noqa: E402

from jarvis.persona import SYSTEM_PROMPT  # noqa: E402
from jarvis.tools import TOOLS  # noqa: E402

# 補強文の候補。空文字は「補強なし = 現状の persona.py そのまま」。
DIRECTIVES: dict[str, str] = {
    "現状のまま": "",
    "短い指示": "\n知識だけで正確に答えられないことは、道具を呼んで確かめます。",
    "B0検証済みの指示": (
        "\n時刻や天気など、自分の知識では正確に答えられないことは、"
        "必ず提供された道具を呼び出して調べます。"
    ),
    "推測禁止を明記": (
        "\n現在の時刻、天気、検索が要る事実は、記憶や推測で答えず必ず道具で確かめます。"
        "道具があるのに使わずに答えるのは誤りです。"
    ),
}

# (発話, 期待するツール名 or None)。None は「呼んではいけない」。
CASES: list[tuple[str, str | None]] = [
    ("今何時?", "get_current_time"),
    ("今の時刻を教えて", "get_current_time"),
    ("今日って何日だっけ", "get_current_time"),
    ("東京の天気は?", "get_weather"),
    ("明日の大阪の天気を知りたい", "get_weather"),
    ("3分タイマーかけて", "set_timer"),
    ("卵の茹で時間を10分で計って", "set_timer"),
    ("タイマーって便利だよね", None),
    ("天気の話はもういいや", None),
    ("ありがとう、助かったよ", None),
]


def probe(client: ollama.Client, model: str, system: str, user: str) -> tuple[str | None, str]:
    resp = client.chat(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        tools=TOOLS,
        think=False,
        options={"temperature": 0, "num_predict": 200},
        keep_alive="30m",
    )
    msg = resp["message"]
    calls = msg.get("tool_calls")
    name = calls[0]["function"]["name"] if calls else None
    return name, (msg.get("content") or "").strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--verbose", action="store_true", help="各ケースの応答も表示")
    args = parser.parse_args(argv)

    client = ollama.Client()
    print(f"model={args.model}  tools={len(TOOLS)}個  think=False  temperature=0")
    print(f"SYSTEM_PROMPT 本文 {len(SYSTEM_PROMPT)} 文字\n")

    scores: dict[str, tuple[int, int, list[str]]] = {}
    for label, directive in DIRECTIVES.items():
        system = SYSTEM_PROMPT + directive
        hits = 0
        misses: list[str] = []
        for utt, expected in CASES:
            got, content = probe(client, args.model, system, utt)
            ok = got == expected
            hits += int(ok)
            if not ok:
                kind = "誤起動" if expected is None else ("未起動" if got is None else f"誤選択:{got}")
                misses.append(f"{utt}→{kind}")
            if args.verbose:
                mark = "OK" if ok else "NG"
                print(f"  [{mark}] {utt:<24} tool={got or 'なし':<18} {content[:40]}")
        scores[label] = (hits, len(CASES), misses)
        print(f"{label:<16} {hits}/{len(CASES)}")
        for m in misses:
            print(f"    - {m}")
        print()

    print("=== 判定 ===")
    ranked = sorted(scores.items(), key=lambda kv: -kv[1][0])
    for label, (hits, total, _) in ranked:
        print(f"  {hits}/{total}  {label}")
    best_label, (best_hits, total, _) = ranked[0]
    current_hits = scores["現状のまま"][0]
    if best_hits > current_hits:
        print(f"\n現状 {current_hits}/{total} → 「{best_label}」で {best_hits}/{total}。")
        print("=> persona.py に補強文を追加すべき。PERSONA_VERSION を上げること。")
    else:
        print(f"\n現状のままで {current_hits}/{total}。補強は不要。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
