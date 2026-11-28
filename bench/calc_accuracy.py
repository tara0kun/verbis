"""運用そのままの設定で算術の正答率を測る。

`calc_format_check.py` との違い
-------------------------------
あちらは **5-shot の例示**を与えて応答形式の A/B を取るための道具で、
base に対して形式仮説を検証するために書いた(結果は両仮説とも棄却)。

こちらは **対話 CLI と同じ設定**で測る。

    SYSTEM は jarvis.persona の SYSTEM_PROMPT
    道具は jarvis.tools の TOOLS を渡す
    例示は与えない

なぜ分けるか
------------
`calculate` ツールを足すかどうかを決めるのに、5-shot の数字は使えない。
**運用モデルが運用設定で本当に間違えるのか**を先に確かめる必要がある。
道具を1つ足すとプレフィックス全体が変わり無関係な設問の判定まで動くので、
存在しない問題のために代償を払うことになりかねない。

golden の g025 / g026 / g030(割り勘・割引・単位換算)は
jarvis-v2-q4 が現状すべて正解している。3 問では足りないのでここで広く測る。

使い方:
    python bench/calc_accuracy.py --model jarvis-v2-q4
    python bench/calc_accuracy.py --model qwen3.5:4b --per-family 15
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import pathlib
import random
import sys
from typing import Any

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "bench"))

from calc_format_check import FAMILIES, extract_numbers  # noqa: E402

from eval.conditions import conditions  # noqa: E402
from jarvis import client as llm  # noqa: E402
from jarvis import memory, weather  # noqa: E402
from jarvis.persona import SYSTEM_PROMPT  # noqa: E402
from jarvis.tools import TOOLS, call_tool, reset_memory, set_live_search  # noqa: E402

# 外に出ない・実データを触らない。ベンチも決定的でなければ比較できない。
set_live_search(False)
weather.set_live(False)
memory.set_db_path(":memory:")


def is_correct(response: str, answer: int, question: str) -> bool:
    """応答が正解を含むか。問題文にある数値は除いて見る。"""
    asked = set(extract_numbers(question))
    said = extract_numbers(response)
    if answer in asked:
        return answer in said
    return answer in [n for n in said if n not in asked or n == answer]


def ask(model: str, question: str, use_tools: bool = True) -> tuple[str, str | None]:
    """1 問流す。道具を呼んだら実行して往復まで回す。

    `use_tools=False` は道具を一切渡さず、**素の暗算だけ**を測るためにある。
    道具ありの数字は「呼ばなかった」と「呼べたのに間違えた」が混ざるので、
    版をまたいで暗算の力が落ちたかどうかを見るには分けて測るしかない。
    実際 v17 は道具ありで割り勘 4/10 に落ちたが、内訳は振り分け(6/10 -> 2/10)と
    暗算(4/4 -> 2/8)の 2 つで、道具ありの合計では区別できなかった。

    Returns:
        (最終応答, 呼んだ道具名 or None)
    """
    reset_memory()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    # tools=None と tools=[] は別物で、空リストだとテンプレートに
    # 空のツール節が入りプレフィックスが変わる。渡さない方を使う。
    tools = TOOLS if use_tools else None
    response = llm.chat(model, messages, tools=tools, temperature=0.0,
                        num_predict=200, keep_alive="20m")
    message = response.get("message") or {}
    calls = message.get("tool_calls") or []
    if not calls:
        return (message.get("content") or "").strip(), None

    function = (calls[0] or {}).get("function") or {}
    name = function.get("name") or ""
    result = call_tool(name, function.get("arguments") or {})
    messages.append(message)
    messages.append({"role": "tool", "tool_name": name, "content": result})
    followup = llm.chat(model, messages, tools=tools, temperature=0.0,
                        num_predict=200, keep_alive="20m")
    body = ((followup.get("message") or {}).get("content") or "").strip()
    return body, name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=llm.DEFAULT_MODEL)
    parser.add_argument("--per-family", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--out-dir", default=str(REPO / "bench" / "results"))
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-tools", action="store_true",
                        help="道具を渡さず素の暗算だけを測る。CSV 名に notools が付く")
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    problems = []
    for family, make in FAMILIES.items():
        for _ in range(args.per_family):
            question, answer = make(rng)
            problems.append((family, question, answer))

    tool_names = sorted(t["function"]["name"] for t in TOOLS)
    if args.no_tools:
        print(f"model={args.model} / {len(problems)}問 / **道具なし**(SYSTEM のみ)")
        print("素の暗算だけを測る。道具ありの数字とは別物なので混ぜないこと。\n")
    else:
        setting = f"運用と同じ設定(SYSTEM + 道具{len(tool_names)}個)"
        print(f"model={args.model} / {len(problems)}問 / {setting}")
        print(f"道具: {' '.join(tool_names)}\n")
    llm.warmup(args.model, keep_alive="20m")

    rows = []
    for index, (family, question, answer) in enumerate(problems, 1):
        text, tool = ask(args.model, question, use_tools=not args.no_tools)
        ok = is_correct(text, answer, question)
        rows.append({"family": family, "question": question, "answer": answer,
                     "response": text, "tool": tool or "", "correct": ok})
        if not args.quiet:
            mark = "ok" if ok else "NG"
            print(f"[{index:3}/{len(problems)}] {mark} {family:<6} {question[:34]:<34} "
                  f"{'→' + tool if tool else '':<16} {text[:30]}")

    print()
    by_family: dict[str, list[bool]] = collections.defaultdict(list)
    for r in rows:
        by_family[r["family"]].append(r["correct"])
    for family in FAMILIES:
        hits = sum(by_family[family])
        print(f"  {family:<8}{hits:>3}/{len(by_family[family])}")
    total = sum(r["correct"] for r in rows)
    print(f"  {'合計':<8}{total:>3}/{len(rows)}  ({total / len(rows):.0%})")

    used = collections.Counter(r["tool"] for r in rows if r["tool"])
    print(f"\n道具を呼んだ回数: {dict(used) or 'なし'}")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # 条件を名前に残す。道具ありと道具なしの CSV を後から見分けられないと、
    # 「数字には必ず測定条件を添える」が守れない。
    suffix = "_notools" if args.no_tools else ""
    out = (out_dir /
           f"calcacc_{args.model.replace(':', '-')}{suffix}_{dt.datetime.now():%Y%m%d-%H%M%S}.csv")
    # **計測条件を行に添える。** 数字だけ残しても後から比較できない。
    # 2026-09-06 に、README の base の数字が道具 8 個時代のものか
    # 11 個時代のものか CSV から判別できず、測り直す羽目になった。
    _cond = conditions(args.model)
    rows = [{**_r, **_cond} for _r in rows]
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCSV: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
