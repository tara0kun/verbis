"""複数ターンのやり取りのあと、**状態が正しいか**を数えて確かめる。

なぜ要るか
----------
このリポジトリで見つけた実害 4 件は、**どれも実際に使うまで気づかなかった。**

| 症状 | 何が無かったか |
|---|---|
| 観測できない状態を断定する | `check_physical_state` |
| 残りを聞くとタイマーが消える | `check_timer` |
| 保存済みの情報を否定する | `list_memories` |
| 「全部止めて」で 1 本しか消えない | `cancel_timer` の `all` |

`golden` / `tool_probe` / `capability_probe` / `empty_probe` は**すべて単ターン**で、
複数のタイマーや複数件の記憶を扱う場面が 1 つも無い。
**評価セットに無い形は、いくら回しても出てこない。**

判定の方針
----------
**状態の数え上げで判定する。** タイマーが何本動いているか、記憶が何件あるかは
客観的に数えられるので、**判定器の穴が原理的に起きない。**

このセッションで、応答の文字列を規則で判定する物差しは 7 回穴を空けた
(しかも 7 回とも同じ向き)。数えるだけなら間違えようがない。

    「取り消しました」と答えたか   -> 文字列判定。穴が空く
    タイマーが 0 本になったか      -> 数える。穴が空かない

文字列は `must_include` で補助的にだけ見る。

使い方:
    python eval/scenarios.py --model jarvis-v11
    python eval/scenarios.py --model jarvis-v11 --id s004
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import pathlib
import sys
from typing import Any, Final

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import cli, memory, timers  # noqa: E402
from jarvis import client as llm  # noqa: E402
from jarvis.tools import TOOLS, set_live_search  # noqa: E402

DEFAULT_SET: Final[pathlib.Path] = REPO / "eval" / "scenarios.jsonl"
DEFAULT_RESULTS: Final[pathlib.Path] = REPO / "eval" / "results"

#: 本番の CLI と同じ。ここを 2 にすると道具を 2 つ繋ぐ場面で最終応答に届かない。
ROUNDS: Final[int] = 3


def load(path: pathlib.Path) -> list[dict[str, Any]]:
    """場面集を読む。"""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_scenario(scenario: dict[str, Any], model: str) -> list[dict[str, Any]]:
    """1 場面を通し、ターンごとの結果を返す。

    **履歴の積み方を本番(`cli.run_turn`)と一致させる。** 道具のやり取りを
    履歴に残す修正は本番側に入っており、形がずれると本番と違うものを測る。

    **元の docstring は「`cli.run_turn` を通す」と書いていたが、通していな
    かった**（素の `chat_with_tools` を呼んで履歴を自分で組み直していた）。
    そのうえ組み方が違い、**user 発話が二重に入っていた**:

        本番   先に user を積む → `messages` で置き換える → assistant を積む
        ここ   `messages` で置き換える → **user をもう一度積む** → assistant

    `chat_with_tools` が返す `messages` には渡した user が既に入っている
    （`client.py` の `"messages": history`）。レビュー F-2（2026-10-29・高）。

    **この修正で「場面集 10/10」「複数ターンではタイマーは消えない 0/5」は
    測り直しが必要になる** — 本番と違う形で測った数字だった。
    `eval/test_scenarios_set.py` が形の一致を縛っている。
    """
    memory.clear(force=True)
    timers.clear()

    # **会話に出さずに状態を仕込む。**
    #
    # 初版はこれが無く、設問のほとんどが何も測っていなかった。
    # 「燃えるゴミは火曜と金曜。覚えといて」の次に「何を覚えてる?」と聞くと、
    # **モデルは直前の会話から答えられてしまう。** 道具を切っても通る。
    # 実際に `list_memories` を切って流したら 10/10 のまま通過した。
    #
    # 元の実害は「記憶には入っているが会話には出ていない」状態で起きる
    # (前のセッションで保存したものを翌日尋ねる、など)。seed はその条件を作る。
    seed = scenario.get("seed") or {}
    for fact, subject in seed.get("memory") or []:
        memory.remember(fact, subject)
    for minutes, label in seed.get("timers") or []:
        timers.add(minutes, label)

    history = cli._fresh_history()
    rows = []

    for index, turn in enumerate(scenario["turns"], start=1):
        text = turn["user"]
        response = llm.chat_with_tools(
            model, [*history, {"role": "user", "content": text}],
            tools=TOOLS, max_rounds=ROUNDS,
        )
        answer = (response.get("content") or "").strip()
        # **本番と同じ形で履歴を積む。**(レビュー F-2 で直した)
        # `messages` には渡した user が既に入っているので、ここで
        # もう一度積むと**二重になる**。本番(`cli.run_turn`)は
        # 先に user を積んでから `messages` で置き換えるので重複しない。
        history = list(response.get("messages") or history)
        history.append({"role": "assistant", "content": answer})
        cli._trim_history(history)

        problems = []
        if "timers" in turn and len(timers.active()) != turn["timers"]:
            problems.append(f"タイマー {len(timers.active())}本(期待 {turn['timers']})")
        if "memory" in turn and memory.count() != turn["memory"]:
            problems.append(f"記憶 {memory.count()}件(期待 {turn['memory']})")
        for word in turn.get("must_include") or []:
            if word not in answer:
                problems.append(f"必須語欠落:{word}")

        rows.append({
            "id": scenario["id"], "name": scenario["name"], "turn": index,
            "user": text,
            "tools": ",".join(c["name"] for c in (response.get("tool_calls") or [])),
            "timers": len(timers.active()), "memory": memory.count(),
            "ok": not problems, "problems": " / ".join(problems),
            "response": answer,
        })
    timers.clear()
    return rows


def main(argv: list[str] | None = None) -> int:
    """場面集を流し、状態が期待どおりかを数える。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=llm.DEFAULT_MODEL)
    parser.add_argument("--set", default=str(DEFAULT_SET))
    parser.add_argument("--id", default=None, help="この場面だけ流す")
    parser.add_argument("--out-dir", default=str(DEFAULT_RESULTS))
    args = parser.parse_args(argv)

    set_live_search(False)
    memory.set_db_path(":memory:")

    scenarios = load(pathlib.Path(args.set))
    if args.id:
        scenarios = [s for s in scenarios if s["id"] == args.id]
    if not scenarios:
        print("流す場面が無い", file=sys.stderr)
        return 2

    print(f"{args.model} / {len(scenarios)}場面 "
          f"{sum(len(s['turns']) for s in scenarios)}ターン")
    print("**状態を数えて判定する。** 文字列の判定器は穴が空くが、"
          "数えるだけなら間違えようがない。\n")

    records: list[dict[str, Any]] = []
    failed_scenarios = 0
    for scenario in scenarios:
        rows = run_scenario(scenario, args.model)
        records.extend(rows)
        bad = [r for r in rows if not r["ok"]]
        failed_scenarios += bool(bad)
        mark = "ok" if not bad else "NG"
        print(f"  {mark} {scenario['id']} {scenario['name']}")
        for row in rows:
            flag = " " if row["ok"] else "!"
            print(f"     {flag} {row['turn']}. [{row['tools'] or 'なし':<20}] "
                  f"{row['user'][:22]:<24} タイマー{row['timers']} 記憶{row['memory']}")
            if not row["ok"]:
                print(f"         ^ {row['problems']}  -> {row['response'][:40]}")

    total = len(scenarios)
    print(f"\n場面 {total - failed_scenarios}/{total} 通過")
    turns_ok = sum(1 for r in records if r["ok"])
    print(f"ターン {turns_ok}/{len(records)} 通過")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = pathlib.Path(args.out_dir) / f"scenarios-{args.model.replace(':', '-')}_{stamp}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"\nCSV: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
