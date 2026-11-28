"""ツール定義が「道具の要らない設問」に課している税を測る。

なぜ要るのか
------------
2026-09-03 に、**道具を 1 つも呼ぶ必要が無い設問でも、プロンプトに
ツール定義があるだけで成績が落ちる**ことが分かった(golden の道具なし比較)。

    道具を期待しない 52 問     道具あり  道具なし   差
    base qwen3.5:4b            33/52     42/52     +9
    jarvis-v11                 46/52     50/52     +4
    jarvis-v18                 49/52     51/52     +2

README は以前から「**道具を足すと全問の結果が動く**」「同じ v11 で道具 8 個 65 /
11 個 63」と記録していたが、**動く理由が数字になっていなかった**。
プレフィックスが変わるからというより、**ツール定義そのものが素の応答能力を
削っている**、と読める。

だが測ったのは **11 個と 0 個の 2 点だけ**で、その間は分からない。
道具を足すかどうかの判断には「その道具が稼ぐ分」と「全問に課金される分」を
並べる必要があるので、**曲線が要る。**

何を測るか
----------
`eval/golden_set.jsonl` のうち **道具を期待しない設問だけ**を、渡す道具を
変えながら流し、合格数の変化を見る。

- **採点は `eval/harness.py` の `run_case` をそのまま使う。**
  自前で書くと判定が微妙にずれる。差し替えるのは `chat_fn` だけで、
  そこで `tools` を絞る
- 入力トークン数も一緒に出す。**効いているのが「個数」なのか
  「総トークン数」なのか**を分けるため

2026-09-04 の実測では **比例しなかった**。base の税は道具 3 個で 2、
6 個で 8、9 個で 7、11 個で 8。トークンが 1.7 倍になる区間で税が 4 倍になり、
そこから先は増えない。跳ぶ区間に入っているのは web_search / remember_fact /
recall_fact の 3 つである。

使い方:
    python bench/tool_tax.py --model jarvis-v18
    python bench/tool_tax.py --model qwen3.5:4b --counts 0 6 11

順序の交絡を分けたいときは道具の組を明示する。**「4〜6 番目だから高い」のか
「その 3 つが高い」のか**は、先頭から切るだけでは分けられない。
同じ個数で中身の違う組を並べること(`--set` を繰り返す)。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import pathlib
import statistics
import sys
from typing import Any

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

from harness import DEFAULT_GOLDEN, load_golden, run_case  # noqa: E402

from jarvis import client as llm  # noqa: E402
from jarvis.tools import TOOLS  # noqa: E402

#: 既定で見る道具数。0 と 11 は 2026-09-03 に測ってあるので、間を埋めるのが主眼。
DEFAULT_COUNTS: tuple[int, ...] = (0, 3, 6, 9, 11)


def _subset_chat(names: list[str]):
    """`tools` を指定した名前だけに絞ってから chat を呼ぶ関数を返す。

    `run_case` は `chat_fn(..., tools=...)` の形で呼ぶので、ここで差し替えれば
    **採点も道具実行も harness のまま**で、渡す道具だけ変えられる。

    空のときは `tools=None` を渡す。**空リストではない。**
    空リストだとチャットテンプレートに空のツール節が入り、
    プレフィックスが「道具なし」と別物になる。
    """
    keep = set(names)

    def chat(*args: Any, **kwargs: Any) -> Any:
        tools = kwargs.get("tools")
        if tools is not None:
            picked = [t for t in tools if t["function"]["name"] in keep]
            kwargs["tools"] = picked or None
        return llm.chat(*args, **kwargs)

    return chat


def measure(model: str, names: list[str], cases: list[dict[str, Any]],
            *, quiet: bool = False) -> dict[str, Any]:
    """指定した道具だけを渡して `cases` を流し、合格数と入力トークンを返す。"""
    rows = []
    for index, case in enumerate(cases, 1):
        row = run_case(case, model=model, chat_fn=_subset_chat(names))
        rows.append(row)
        if not quiet:
            mark = "ok" if row["passed"] else "NG"
            print(f"  [{index:3}/{len(cases)}] {mark} {case['id']}", end="\r")
    if not quiet:
        print(" " * 40, end="\r")
    passed = sum(1 for r in rows if r["passed"])
    # prefix cache が効くと prompt_tokens が消える行があるので、取れた分だけ見る。
    tokens = [int(r["prompt_tokens"]) for r in rows
              if str(r.get("prompt_tokens") or "").isdigit()]
    return {
        "names": names,
        "passed": passed,
        "total": len(rows),
        "prompt_tokens": round(statistics.median(tokens)) if tokens else "",
        "rows": rows,
    }


def resolve(spec: str, all_names: list[str]) -> tuple[str, list[str]]:
    """`--set` の指定を (見出し, 道具名の並び) にする。

    受け付ける形:
        none                       道具なし
        first:6                    先頭 6 個
        名前,名前,...              その道具だけ
        見出し=名前,名前,...       見出しを付ける
    """
    label, _, body = spec.partition("=")
    if not body:
        label, body = spec, spec
    body = body.strip()
    if body in ("none", "0"):
        return label, []
    if body.startswith("first:"):
        return label, all_names[:int(body.split(":", 1)[1])]
    names = [n.strip() for n in body.split(",") if n.strip()]
    unknown = [n for n in names if n not in all_names]
    if unknown:
        raise SystemExit(f"知らない道具: {unknown} / 使えるのは: {all_names}")
    return label, names


def main(argv: list[str] | None = None) -> int:
    """道具の組を振って税を測り、CSV に残す。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=llm.DEFAULT_MODEL)
    parser.add_argument("--counts", type=int, nargs="+", default=None,
                        help="先頭から何個ずつ試すか。既定 0 3 6 9 11")
    parser.add_argument("--set", action="append", dest="sets", default=None,
                        help="道具の組を明示する。例: --set none --set 'A=first:6'")
    parser.add_argument("--golden", default=str(DEFAULT_GOLDEN))
    parser.add_argument("--out-dir", default=str(REPO / "bench" / "results"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    all_names = [t["function"]["name"] for t in TOOLS]
    if args.sets:
        plans = [resolve(s, all_names) for s in args.sets]
    else:
        counts = [c for c in (args.counts or DEFAULT_COUNTS) if 0 <= c <= len(all_names)]
        plans = [(f"先頭{c}個", all_names[:c]) for c in counts]

    every = load_golden(pathlib.Path(args.golden))
    # **道具を期待する設問は使えない。** 道具を減らすと当然落ちるので、
    # 税ではなく「道具を取り上げた影響」を測ることになってしまう。
    cases = [c for c in every if not (c.get("expect") or {}).get("tool")]
    width = max(len(label) for label, _ in plans)
    print(f"model={args.model} / 道具を期待しない {len(cases)} 問")
    print(f"道具の並び順: {' '.join(all_names)}")
    print()

    llm.warmup(args.model)
    results = []
    for label, names in plans:
        got = measure(args.model, names, cases, quiet=args.quiet)
        got["label"] = label
        results.append(got)
        print(f"  {label:<{width}} 道具{len(names):3}個  {got['passed']:3}/{got['total']}"
              f"  入力 {got['prompt_tokens'] or '-'} tok")

    base = next((r for r in results if not r["names"]), None)
    if base:
        print()
        print("[税] 道具なしを基準にした落ち幅")
        for r in results:
            extra = (int(r["prompt_tokens"]) - int(base["prompt_tokens"])
                     if r["prompt_tokens"] and base["prompt_tokens"] else "")
            print(f"  {r['label']:<{width}} 道具{len(r['names']):3}個"
                  f"  合格 {r['passed']:3}/{r['total']}"
                  f"  税 {base['passed'] - r['passed']:>3} 問"
                  f"  入力 +{extra if extra != '' else '-'} tok")
    print()
    print("**道具を足すかどうかは、その道具が稼ぐ分とこの税を並べて決めること。**")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    out = out_dir / f"tooltax_{args.model.replace(':', '-')}_{stamp}.csv"
    fields = ["model", "label", "tools", "tool_names", "passed", "total",
              "prompt_tokens", "case_id", "passed_case"]
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in results:
            for row in r["rows"]:
                writer.writerow({
                    "model": args.model, "label": r["label"], "tools": len(r["names"]),
                    "tool_names": " ".join(r["names"]),
                    "passed": r["passed"], "total": r["total"],
                    "prompt_tokens": r["prompt_tokens"],
                    "case_id": row["id"], "passed_case": row["passed"],
                })
    print(f"CSV: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
