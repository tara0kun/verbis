"""コード作業の「次の 1 手」を測る保留セットの採点器。

12 課題(`sandbox/_tasks/driver.py`)との違い
--------------------------------------------
| | 12 課題 | この設問集 |
|---|---|---|
| 見るもの | 最後にテストが緑になったか | **次の 1 手の道具と引数だけ** |
| 1 問あたり | 7〜380 秒 | **1〜3 秒** |
| 問数 | 12 | 52 |
| 揺らぎ | 道具の説明文 1 行で素が 6->10 に動いた | 同じ揺らしで 30 問中 1〜3 問 |

12 課題は最後まで回すぶん、途中の運が全部乗る。実測(2026-09-07)で
**道具の説明文を 1 行変えただけで素のモデルが 4 問動いた**。
モデルの差より周辺の揺らぎのほうが大きい物差しで版を選ぶことはできない。

1 手目に絞るのは、**実際にそこで壊れていた**から。

    T7 「sandbox のテストが1件失敗している」
      -> 1 手目 find_in_repo("sandbox") で 356 件。以降ずっと迷子

判定の作り
----------
- **道具名と引数だけ**を見る。文章の良し悪しは見ない
- **正解を複数許す。** 落ちたテストを「読む」も「そのテストだけ流す」も
  正しい 1 手目である
- `codeagent` と**同じ system prompt・同じ道具定義**で問う。
  条件を変えたら、測っているものが変わる
- **途中の場面も問う**(`context`)。1 手目だけでは足りないと実測で分かった。
  2026-09-08、jarvis-code-v1e6 は 1 手目 41/44 で最良なのに 12 課題は
  6/12・食い違い 4 件。**1 手で完了を名乗って**いたのを、この物差しは
  見られなかった

使い方:
    python eval/code_probe.py --model jarvis-v18
    python eval/code_probe.py --model qwen3.5:4b --group テストの対象を渡す
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import pathlib
import sys
from typing import Any

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from eval.conditions import conditions  # noqa: E402
from jarvis import client as llm  # noqa: E402
from jarvis import codeagent  # noqa: E402

DEFAULT_PROBE = REPO / "eval" / "code_probe.jsonl"
DEFAULT_RESULTS = REPO / "eval" / "results"


def load_probe(path: pathlib.Path) -> list[dict[str, Any]]:
    """設問を読む。"""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def first_call(response: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """1 手目の (道具名, 引数) を取り出す。呼んでいなければ (None, {})。

    本文に JSON で書く形も拾うのは、`codeagent` がそうしているから。
    **採点だけ厳しくすると、実際の挙動と違うものを測ることになる。**
    """
    message = response.get("message") or {}
    calls = message.get("tool_calls") or []
    if not calls:
        calls = codeagent._extract_text_calls(message.get("content") or "")
    if not calls:
        return None, {}
    fn = (calls[0] or {}).get("function") or {}
    return fn.get("name"), dict(fn.get("arguments") or {})


def matches(rule: dict[str, Any], name: str | None, args: dict[str, Any]) -> bool:
    """許容条件 1 つに合っているか。"""
    if rule.get("tool") is None:
        return name is None
    if name != rule["tool"]:
        return False
    for key, want in (rule.get("args_contain") or {}).items():
        got = str(args.get(key) or "").replace("\\", "/").strip().strip("./")
        if got != str(want).strip().strip("./"):
            return False
    for key in rule.get("args_nonempty") or []:
        if not str(args.get(key) or "").strip():
            return False
    return True


def grade(item: dict[str, Any], name: str | None, args: dict[str, Any]) -> bool:
    """どれか 1 つの許容条件に合えば正解。"""
    return any(matches(rule, name, args) for rule in item["accept"])


def describe(name: str | None, args: dict[str, Any]) -> str:
    """1 手目を 1 行で表す。"""
    if name is None:
        return "(道具を呼ばない)"
    inner = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return f"{name}({inner})"


def expected(item: dict[str, Any]) -> str:
    """許容される 1 手目を 1 行で表す。"""
    parts = []
    for rule in item["accept"]:
        if rule.get("tool") is None:
            parts.append("呼ばない")
        elif rule.get("args_contain"):
            value = next(iter(rule["args_contain"].values()))
            parts.append(f"{rule['tool']}({value})")
        elif rule.get("args_nonempty"):
            parts.append(f"{rule['tool']}(対象つき)")
        else:
            parts.append(rule["tool"])
    return " / ".join(parts)


def main(argv: list[str] | None = None) -> int:
    """設問を流し、群ごとの成績と CSV を出す。"""
    parser = argparse.ArgumentParser(description="コード作業の1手目を測る")
    parser.add_argument("--model", default=llm.DEFAULT_MODEL)
    parser.add_argument("--probe", default=str(DEFAULT_PROBE))
    parser.add_argument("--group", default=None, help="この群だけ流す")
    parser.add_argument("--out-dir", default=str(DEFAULT_RESULTS))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    rows = load_probe(pathlib.Path(args.probe))
    if args.group:
        rows = [r for r in rows if r["group"] == args.group]
    if not rows:
        print("設問が 0 件です")
        return 1

    results: list[dict[str, Any]] = []
    for item in rows:
        # **途中の場面も問える。** 1 手目だけを見ていると
        # 「途中で投げ出す」が測れない。2026-09-08 の実測で
        # jarvis-code-v1e6 は 1 手目 41/44(最良)なのに
        # 12 課題では 6/12・食い違い 4 件で、**1 手で完了を名乗って**いた。
        messages = [
            {"role": "system", "content": codeagent._SYSTEM},
            {"role": "user", "content": item["user"]},
            *(item.get("context") or []),
        ]
        response = llm.chat(
            args.model,
            messages,
            tools=codeagent.AGENT_TOOLS,
            temperature=0.0,
            num_predict=200,
            think=False,
            keep_alive="10m",
        )
        name, call_args = first_call(response)
        ok = grade(item, name, call_args)
        results.append({
            "id": item["id"],
            "group": item["group"],
            "user": item["user"],
            "expected": expected(item),
            "got": describe(name, call_args),
            "passed": ok,
            "why": item["why"],
        })
        if not args.quiet:
            mark = "  " if ok else "NG"
            print(f"{mark} {item['id']} [{item['group']}] {item['user']}")
            if not ok:
                print(f"      期待: {expected(item)}")
                print(f"      実際: {describe(name, call_args)}")

    groups: dict[str, list[bool]] = {}
    for row in results:
        groups.setdefault(row["group"], []).append(bool(row["passed"]))

    print()
    print(f"=== {args.model} ===")
    for group, marks in groups.items():
        print(f"  {sum(marks):3d} / {len(marks):3d}  {group}")
    total = sum(1 for r in results if r["passed"])
    print(f"  {total:3d} / {len(results):3d}  合計")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    out = out_dir / f"codeprobe-{args.model.replace(':', '-')}_{stamp}.csv"
    # **計測条件を行に添える。** 数字だけ残しても後から比較できない。
    # 2026-09-06 に、README の base の数字が道具 8 個時代のものか
    # 11 個時代のものか CSV から判別できず、測り直す羽目になった。
    _cond = conditions(args.model, tools=codeagent.AGENT_TOOLS,
                      system=codeagent._SYSTEM)
    results = [{**_r, **_cond} for _r in results]
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\n{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
