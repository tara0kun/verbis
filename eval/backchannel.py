"""相槌に対する応答が潰れていないかを測る。

なぜ要るか
----------
実使用で、短い相槌に不自然な応答が返るのを見つけた。

    今日は寒いね   -> 「はい、お見せください。」
    なるほどね     -> 「おっしゃいますね。」
    おつかれさま   -> 「いえ、お気遣いください。」

**私はここで仮説を 2 回立てて 2 回外した。** どちらも 5 件を眺めての判断だった。

独立検証で原因が分かった。**特定の発話が壊れているのではない。相槌クラス全体で
出力分布が潰れており、greedy がほぼコイントスで 1 つを選んでいる。**

    今日は寒いね  '見' lp=-1.703 | 次点 '気' -1.87   0.17 nat 差
    さむいね     '気' lp=-2.347 | 次点 '見' -2.60   0.25 nat 差

同じ分布で勝者が逆転しているだけ。`top_k` と `seed` を外して 8 回振ると
8 回とも別の応答になり、大半が日本語として崩壊する。

なぜ「応答が正しく見えるか」で測らないのか
------------------------------------------
**近接タイなので、どんな変更でも 5 件中 2〜3 件はひっくり返る。**
5 件を眺めて「直った」と判断すると、コイントスの結果に意味を読むことになる。
私が仮説を 2 回外したのはこれが理由。

そこで**崩壊率**で測る。相槌はそれぞれ違う返しをすべきものなので、
**同じ応答が何度も出てくること自体が異常**である。これは数え上げなので
判定器の穴が入らない(このセッションで文字列の判定器は 8 回穴を空けた)。

    異なる応答が 20/20  -> 潰れていない
    異なる応答が 12/20  -> 8 件が使い回されている

実測(道具 11 個、22 件):

    base qwen3.5:4b  22/22   最頻 1 回   **道具の誤発火 5 件**
    jarvis-v2-q4     17/22   最頻 4 回   道具 0 件
    jarvis-v11       16/22   最頻 5 回「承知しました。」  道具 0 件
    jarvis-v11 --think 17/22 最頻 5 回   道具 0 件

**この物差しの限界を先に書く。**

**base の 22/22 は「良い」ことを意味しない。** 中身を読むと:

    うんうん   -> 「うんうん、承知いたしました。何かお手伝いできることはありますか？」
    たしかに   -> 「同意をありがとうございます。何かお手伝いできることはありますか？」
    なるほどね -> 「あなたの発言を受け取りました。何かお手伝いできることはありますか？」

**毎回違うのは前半だけで、後半は同じ定型。** しかも人格が明示的に禁じている
「他に何か」で締める形そのものである。**崩壊率はこの違いを見分けられない。**

したがってこの数字は**同じモデル系列の中で比べるときだけ**意味を持つ。
base との比較には使えない。中身は必ず読むこと。

`--think` も 16 -> 17 でほぼ効かない。5 件で見たときは効くように見えたが、
22 件では差が無く、「今日は寒いね」では**空応答**になる。
**5 件で判断してはいけないという教訓が、打ち手の評価でもそのまま当てはまった。**

使い方:
    python eval/backchannel.py --model jarvis-v11
    python eval/backchannel.py --model jarvis-v11 --think
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import pathlib
import sys
from typing import Any, Final

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from eval.conditions import conditions  # noqa: E402
from jarvis import client as llm  # noqa: E402
from jarvis import memory  # noqa: E402
from jarvis.persona import SYSTEM_PROMPT  # noqa: E402
from jarvis.tools import TOOLS, set_live_search  # noqa: E402

DEFAULT_PROBE: Final[pathlib.Path] = REPO / "eval" / "backchannel_probe.jsonl"
DEFAULT_RESULTS: Final[pathlib.Path] = REPO / "eval" / "results"

#: 相槌で道具を呼ぶのは基本的に誤り。
#:
#: base は「今日は寒いね」で `get_weather`、「じゃあまたね」で `get_current_time` を
#: 呼んだ。fine-tune はこれを直しているので、**道具の発火も併せて数える**
#: (相槌を直そうとして道具の誤発火が戻るのを見逃さないため)。
TOOL_IS_WRONG: Final[bool] = True


def load(path: pathlib.Path) -> list[dict[str, Any]]:
    """保留セットを読む。"""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main(argv: list[str] | None = None) -> int:
    """相槌の崩壊率を測る。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=llm.DEFAULT_MODEL)
    parser.add_argument("--probe", default=str(DEFAULT_PROBE))
    parser.add_argument("--think", action="store_true",
                        help="thinking を有効にする(実測で最も効くが TTFT を払う)")
    parser.add_argument("--out-dir", default=str(DEFAULT_RESULTS))
    args = parser.parse_args(argv)

    set_live_search(False)
    memory.set_db_path(":memory:")
    rows = load(pathlib.Path(args.probe))

    print(f"{args.model} / 相槌 {len(rows)}件" + (" / think=True" if args.think else ""))
    print("**崩壊率で測る。** 相槌はそれぞれ違う返しをすべきなので、"
          "同じ応答が何度も出ること自体が異常。\n")

    records: list[dict[str, Any]] = []
    for row in rows:
        response = llm.chat_with_tools(
            args.model,
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": row["user"]}],
            tools=TOOLS, max_rounds=3, think=args.think,
        )
        answer = (response.get("content") or "").strip()
        tools = ",".join(c["name"] for c in (response.get("tool_calls") or []))
        records.append({
            "id": row["id"], "user": row["user"],
            "tool": tools, "response": answer,
        })
        print(f"  [{tools or '-':<18}] {row['user'][:14]:<16} {answer[:48]}")

    answers = [r["response"] for r in records]
    counts = collections.Counter(answers)
    distinct = len(counts)
    top_text, top_n = counts.most_common(1)[0]
    with_tool = sum(1 for r in records if r["tool"])

    print(f"\n異なる応答 {distinct}/{len(records)}")
    print(f"最頻 {top_n}回「{top_text[:40]}」")
    print(f"道具を呼んだ {with_tool}件(相槌では基本的に誤り)")
    if top_n > 1:
        print("\n使い回されている応答:")
        for text, n in counts.most_common():
            if n <= 1:
                break
            users = [r["user"] for r in records if r["response"] == text]
            print(f"  {n}回「{text[:36]}」 <- {'、'.join(users)}")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = "-think" if args.think else ""
    out = (pathlib.Path(args.out_dir)
           / f"backchannel-{args.model.replace(':', '-')}{suffix}_{stamp}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    # **計測条件を行に添える。** 数字だけ残しても後から比較できない。
    # 2026-09-06 に、README の base の数字が道具 8 個時代のものか
    # 11 個時代のものか CSV から判別できず、測り直す羽目になった。
    _cond = conditions(args.model)
    records = [{**_r, **_cond} for _r in records]
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"\nCSV: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
