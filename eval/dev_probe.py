"""開発モードの道具選択を測る。**手作業だった計測を道具にする。**

なぜ要るか
----------
`docs/devtools.md` にはこう書いてある。

> **ツールを 6 個から 12 個に増やしても、4B の選択精度は落ちなかった。**
> 12 発話(開発6 / 既存3 / 呼んではいけない3)で **12/12 正解**。

この計測は**手作業で、道具として残っていない。** そのため道具が
21 個(家事 11 + 開発 10)に増えたいまも、測り直せなかった。
**繰り返せない計測は維持できない。**

何を見るか
----------
道具税(2026-09-04 の実測)がある以上、開発用の 10 個を足すことは
**家事の側を落としうる**。だから両方を同じ設問集に入れる。

    開発を頼む     dev_* が出ること
    家事を頼む     **開発の道具が割り込まないこと**   <- 税はここに出る
    雑談           何も呼ばないこと

`--write` を付けると書き込み系(`dev_code_task` / `dev_repair` /
`dev_checkpoint` / `dev_run_command`)も載せる。既定は載せない。
**危ない側を既定にしない**という CLI の設計に合わせてある。

使い方:
    python eval/dev_probe.py --model jarvis-v18
    python eval/dev_probe.py --model jarvis-v18 --write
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
from jarvis import devtools  # noqa: E402
from jarvis.persona import SYSTEM_PROMPT  # noqa: E402
from jarvis.tools import TOOLS  # noqa: E402

DEFAULT_PROBE = REPO / "eval" / "dev_probe.jsonl"
DEFAULT_RESULTS = REPO / "eval" / "results"


def load_probe(path: pathlib.Path) -> list[dict[str, Any]]:
    """設問を読む。"""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def called(response: dict[str, Any]) -> str | None:
    """1 手目に呼んだ道具の名前。呼んでいなければ None。"""
    calls = ((response.get("message") or {}).get("tool_calls")) or []
    if not calls:
        return None
    return ((calls[0] or {}).get("function") or {}).get("name")


def grade(item: dict[str, Any], name: str | None) -> bool:
    """期待どおりか。`accept` に複数あればどれでもよい。"""
    accept = item.get("accept")
    if accept is None:
        return name is None
    return name in accept


def main(argv: list[str] | None = None) -> int:
    """設問を流し、群ごとの成績と CSV を出す。"""
    parser = argparse.ArgumentParser(description="開発モードの道具選択を測る")
    parser.add_argument("--model", default=llm.DEFAULT_MODEL)
    parser.add_argument("--probe", default=str(DEFAULT_PROBE))
    parser.add_argument("--write", action="store_true",
                        help="書き込み系の道具も載せる(既定は載せない)")
    parser.add_argument("--out-dir", default=str(DEFAULT_RESULTS))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    tools = list(TOOLS) + list(devtools.READ_ONLY_DEV_TOOLS)
    if args.write:
        tools += list(devtools.WRITE_DEV_TOOLS)

    rows = load_probe(pathlib.Path(args.probe))
    # 書き込み系を載せていないなら、それを期待する設問は測れない。
    # **測れないものを不正解にしない。**
    names = {(t.get("function") or {}).get("name") for t in tools}
    skipped = [r for r in rows
               if r.get("accept") and not set(r["accept"]) & names]
    rows = [r for r in rows if r not in skipped]

    results: list[dict[str, Any]] = []
    for item in rows:
        response = llm.chat(
            args.model,
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": item["user"]}],
            tools=tools,
            temperature=0.0,
            num_predict=200,
            think=False,
            keep_alive="10m",
        )
        name = called(response)
        ok = grade(item, name)
        results.append({
            "id": item["id"],
            "group": item["group"],
            "user": item["user"],
            "expected": "/".join(item.get("accept") or ["(呼ばない)"]),
            "got": name or "(呼ばない)",
            "passed": ok,
            "why": item.get("why", ""),
        })
        if not args.quiet:
            print(f"{'  ' if ok else 'NG'} {item['id']} [{item['group']}] {item['user']}")
            if not ok:
                print(f"      期待: {results[-1]['expected']}  実際: {results[-1]['got']}")

    groups: dict[str, list[bool]] = {}
    for row in results:
        groups.setdefault(row["group"], []).append(bool(row["passed"]))
    print()
    print(f"=== {args.model}  道具 {len(tools)} 個"
          f"{'(書き込み込み)' if args.write else '(読み取りのみ)'} ===")
    for group, marks in groups.items():
        print(f"  {sum(marks):3d} / {len(marks):3d}  {group}")
    total = sum(1 for r in results if r["passed"])
    print(f"  {total:3d} / {len(results):3d}  合計")
    if skipped:
        print(f"  ({len(skipped)} 問は道具が載っていないので測っていない)")

    cond = conditions(args.model, tools=tools, system=SYSTEM_PROMPT)
    results = [{**r, **cond} for r in results]
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "-write" if args.write else ""
    stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    out = out_dir / f"devprobe-{args.model.replace(':', '-')}{suffix}_{stamp}.csv"
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\n{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
