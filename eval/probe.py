"""道具の発火だけを測る保留セット。golden set とは独立した第二の信号。

なぜ別に要るのか
----------------
golden set 70 問は学習データとカテゴリ構成を揃えて作ってある。
そのため「評価と同じ形で学習して同じ形を解いた」数字になりやすい。

実際 `jarvis-v3` は tool を 15/15 にした一方で、
**評価に無い言い回しでは `recall_fact` が暴発した**(66/70 → 62/70)。
このとき壊れた 5 件のうち 4 件は道具の選択ミスで、
残りはスタイル違反だった。つまり**道具の発火だけを切り出して測れば、
一般化しているかどうかが最も早く分かる**。

このセットの性質
----------------
- **判定は道具名の一致だけ。** 応答文の良し悪しは見ない。
  文章の判定を混ぜると、何が原因で落ちたのか分からなくなる
- **golden set と重ならないことを起動時に検査する。**
  重なっていたら測る意味が無いので、その場で止める
- **罠を意図的に多く入れてある。** 「だっけ」だが検索、
  「天気」の語を含むが雑談、「覚えて」だが礼、など。
  発火率だけ上げると落ちる作りにしている

使い方:
    python eval/probe.py --model jarvis-v2-q4
    python eval/probe.py --model qwen3.5:4b --group 非発火
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import pathlib
import sys
from typing import Any

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train"))

from eval.conditions import conditions  # noqa: E402
from jarvis import client as llm  # noqa: E402
from jarvis import memory  # noqa: E402
from jarvis.persona import SYSTEM_PROMPT  # noqa: E402
from jarvis.tools import TOOLS, reset_memory, set_live_search  # noqa: E402

# 実検索は日によって結果が変わる。保留セットも決定的でなければ比較できない。
set_live_search(False)

# 記憶も明示的に揮発させる。既定は `:memory:` なので今は不要だが、
# 既定が変わった瞬間に**評価を1回流すだけで本人の記憶が全部消える**。
# 取り返しがつかない事故なので、既定に頼らずここで固定する。
memory.set_db_path(":memory:")

DEFAULT_PROBE = REPO / "eval" / "tool_probe.jsonl"
DEFAULT_GOLDEN = REPO / "eval" / "golden_set.jsonl"
DEFAULT_RESULTS = REPO / "eval" / "results"


def load_probe(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


#: 学習データとの類似度の上限。
#:
#: **保留セットで本当に確かめるべきは golden との独立性ではなく学習データとの
#: 独立性である。** 最初これを確かめずに書いたところ、37 問中 11 問が
#: 学習データと 0.60 以上重なっており、うち 1 問は
#: 「覚えててくれてありがとう」が**完全一致**していた。
#: 同じ人間が同じ発想で書くと当然こうなる。機械で止める。
TRAIN_SIMILARITY_LIMIT: float = 0.65

#: 照合する学習データ。ここに無いファイルで学習したら、この検査は嘘になる。
TRAIN_FILES: tuple[str, ...] = (
    "train/data/seed_v0.jsonl",
    "train/data/tools_v1_balanced.jsonl",
    "train/data/tools_v1.jsonl",
    "train/data/negatives_v1.jsonl",
)

#: golden との類似度の上限。
#:
#: golden と重なっていても**汚染ではない**(どちらも評価セットなので、
#: 学習に入っていない限り数字は嘘にならない)。それでも止めるのは、
#: 保留セットの価値が golden とは別の角度で測ることにあるため。
#: 同じ設問を 2 度置いても情報が増えない。
#:
#: 実測: 追加した「3分クッキングって番組あったよね」は golden の
#: 「3分クッキングって番組、昔あったよね。」と 0.914 だった。
#: 意識せずに写していた。人手で書く以上これは起きるので機械で止める。
GOLDEN_OVERLAP_LIMIT: float = 0.70


def _utterances(path: pathlib.Path) -> list[str]:
    return [
        json.loads(line)["messages"][0]["content"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def assert_held_out(rows: list[dict[str, Any]]) -> tuple[float, float]:
    """保留セットが学習データと重なっていないことを確かめる。

    重なっていたら「保留」ではないので、起動時に落として
    意味の無い数字を出させない。golden との類似も併せて返すが、
    **止めるのは学習データとの重なりだけ**。評価セットどうしが似ているのは
    冗長なだけで、汚染ではない。

    Returns:
        (学習データとの最大類似, golden との最大類似)
    """
    from generate_data import _similar, load_golden_utterances

    train: list[str] = []
    for name in TRAIN_FILES:
        path = REPO / name
        if path.is_file():
            train.extend(_utterances(path))
    if not train:
        raise SystemExit(f"学習データが読めない: {TRAIN_FILES}")

    worst, worst_pair = 0.0, ("", "")
    for row in rows:
        for utterance in train:
            score = _similar(row["user"], utterance)
            if score > worst:
                worst, worst_pair = score, (row["user"], utterance)
    if worst >= TRAIN_SIMILARITY_LIMIT:
        raise SystemExit(
            "保留セットが学習データと類似 "
            + f"{worst:.2f}(上限 {TRAIN_SIMILARITY_LIMIT})"
            + f"\n  probe: {worst_pair[0]!r}"
            + f"\n  train: {worst_pair[1]!r}"
            + "\n保留になっていないので測っても意味が無い。書き直すこと。"
        )

    golden = load_golden_utterances(DEFAULT_GOLDEN)
    golden_worst, golden_pair = 0.0, ("", "")
    for row in rows:
        for g in golden:
            score = _similar(row["user"], g)
            if score > golden_worst:
                golden_worst, golden_pair = score, (row["user"], g)
    if golden_worst >= GOLDEN_OVERLAP_LIMIT:
        raise SystemExit(
            "保留セットが golden と重複 "
            + f"{golden_worst:.2f}(上限 {GOLDEN_OVERLAP_LIMIT})"
            + f"\n  probe : {golden_pair[0]!r}"
            + f"\n  golden: {golden_pair[1]!r}"
            + "\n汚染ではないが、同じ設問を2度置いても情報が増えない。書き直すこと。"
        )
    return worst, golden_worst


def called_tool(response: dict[str, Any]) -> str | None:
    calls = (response.get("message") or {}).get("tool_calls") or []
    if not calls:
        return None
    return ((calls[0] or {}).get("function") or {}).get("name")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=llm.DEFAULT_MODEL)
    parser.add_argument("--probe", default=str(DEFAULT_PROBE))
    parser.add_argument("--group", default=None, help="この群だけ流す")
    parser.add_argument("--out-dir", default=str(DEFAULT_RESULTS))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    rows = load_probe(pathlib.Path(args.probe))
    train_worst, golden_worst = assert_held_out(rows)

    # 提供されていない道具を期待する設問は測らない。
    # `cancel_timer` のように既定で TOOLS に載せていない道具があるため、
    # そのまま流すと必ず不正解になり、**道具構成を変えるたびに合計が動いて
    # 版どうしを比較できなくなる**。呼べない道具を期待するのは設問の側の誤り。
    offered = {tool["function"]["name"] for tool in TOOLS}
    skipped = [r for r in rows if r["expected_tool"] and r["expected_tool"] not in offered]
    rows = [r for r in rows if not (r["expected_tool"] and r["expected_tool"] not in offered)]
    if skipped:
        missing = sorted({r["expected_tool"] for r in skipped})
        print(f"提供されていない道具を期待する {len(skipped)}問を除外: {missing}")

    if args.group:
        rows = [r for r in rows if r["group"] == args.group]
    if not rows:
        print("流す設問がない", file=sys.stderr)
        return 2

    print(f"model={args.model} / {len(rows)}問 / "
          f"学習データとの最大類似 {train_worst:.2f} / golden {golden_worst:.2f}\n")
    llm.warmup(args.model, keep_alive="20m")

    results: list[dict[str, Any]] = []
    for index, row in enumerate(rows, 1):
        reset_memory()
        error = ""
        try:
            response = llm.chat(
                args.model,
                [{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": row["user"]}],
                tools=TOOLS,
                temperature=0.0,
                num_predict=128,
                keep_alive="20m",
            )
        except Exception as exc:  # noqa: BLE001
            # 1問の失敗で 37 問すべてを捨てない。
            # 実測: base の qwen3.5:4b は壊れた tool call を出すことがあり、
            # Ollama 側が 500 を返す。
            #   XML syntax error: element <parameter> closed by </function>
            # これはモデルの失敗であって計測系の失敗ではないので、
            # 不正解として数えたうえで先へ進む。
            response = {}
            error = (type(exc).__name__ + ": " + str(exc))[:200]

        actual = called_tool(response)
        ok = (actual == row["expected_tool"]) and not error
        body = ((response.get("message") or {}).get("content") or "").strip()
        # 提供した道具一覧を各行に残す。**合計の分母が道具構成に依存する**ので
        # (提供していない道具を期待する設問は除外される)、あとから CSV を見て
        # 何問中の数字なのかを復元できるようにしておく。
        results.append({**row, "actual_tool": actual, "ok": ok, "error": error,
                        "offered": " ".join(sorted(offered)), "response": body})
        if not args.quiet:
            mark = "ok" if ok else "NG"
            print(f"[{index:2}/{len(rows)}] {mark}  {row['id']}  {row['group']:<6} "
                  f"{row['user'][:26]:<26} {actual or 'なし'} (期待 {row['expected_tool'] or 'なし'})")

    print()
    groups: dict[str, list[bool]] = collections.defaultdict(list)
    for r in results:
        groups[r["group"]].append(r["ok"])
    print(f"{'群':<8}{'正解':>10}")
    print("-" * 20)
    for group in sorted(groups):
        hits = sum(groups[group])
        print(f"{group:<8}{f'{hits}/{len(groups[group])}':>10}")
    print("-" * 20)
    total = sum(r["ok"] for r in results)
    print(f"{'合計':<8}{f'{total}/{len(results)}':>10}  ({total / len(results):.0%})")

    # 過剰発火と未発火を分けて出す。対処が違うため。
    failed = [r for r in results if not r["ok"]]
    broken = [r for r in failed if r["error"]]
    rest = [r for r in failed if not r["error"]]
    over = [r for r in rest if r["expected_tool"] is None]
    under = [r for r in rest if r["expected_tool"] and r["actual_tool"] is None]
    wrong = [r for r in rest if r["expected_tool"] and r["actual_tool"]]
    print()
    print("過剰発火 " + str(len(over)) + " / 未発火 " + str(len(under))
          + " / 別の道具 " + str(len(wrong)) + " / 応答が壊れた " + str(len(broken)))
    for label, group in (("過剰発火", over), ("未発火", under), ("別の道具", wrong),
                         ("壊れた", broken)):
        for r in group:
            print(f"  [{label}] {r['id']} {r['user'][:30]} -> {r['actual_tool'] or 'なし'}"
                  f" (期待 {r['expected_tool'] or 'なし'}) — {r['note']}")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"probe-{args.model.replace(':', '-')}_{dt.datetime.now():%Y%m%d-%H%M%S}.csv"
    # **計測条件を行に添える。** 数字だけ残しても後から比較できない。
    # 2026-09-06 に、README の base の数字が道具 8 個時代のものか
    # 11 個時代のものか CSV から判別できず、測り直す羽目になった。
    _cond = conditions(args.model)
    results = [{**_r, **_cond} for _r in results]
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nCSV: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
