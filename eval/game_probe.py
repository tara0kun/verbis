"""ゲーム画面を**読めているか**だけを測る。助言の良し悪しは測らない。

分けている理由
--------------
外した助言が「見間違い」なのか「判断違い」なのかを混ぜないため。
ここで測るのは読み取りだけで、助言は別に測る。

判定
----
**正解は「画面に描いた文字列」である。** 私が描いたので厳密に分かる。
説明文にその文字列が含まれていれば読めたとみなす。

数値は表記の揺れを許す(「210/300」を「HP: 210 / 300」と書いても正解)。
空白と全角半角を潰してから照合する。

限界
----
**合成画面である。** 実際のゲームの絵(質感のある背景、重なる演出、
小さい字)で同じ成績が出る保証はない。実物が手に入ったら差し替えること。

使い方
------
    python eval/game_probe.py
    python eval/game_probe.py --model qwen2.5vl:3b
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import pathlib
import re
import sys
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

PROBE = REPO / "eval" / "game_probe.jsonl"
IMAGES = REPO / "eval" / "game_probe"
RESULTS = REPO / "eval" / "results"


def _flat(text: str) -> str:
    """照合用に均す。空白を落とし、全角英数を半角にする。"""
    table = str.maketrans(
        "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
        "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ：／，",
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz:/,",
    )
    return re.sub(r"\s+", "", text.translate(table)).lower()


def read_facts(said: str, facts: list[str]) -> list[str]:
    """説明文の中に見つかった正解を返す。"""
    flat = _flat(said)
    return [f for f in facts if _flat(f) in flat]


def main(argv: list[str] | None = None) -> int:
    """全場面を読ませて、読めた割合を出す。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="視覚モデル")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    from jarvis import gamewatch

    model = args.model or gamewatch.DEFAULT_VISION_MODEL
    usable, why = gamewatch.is_available(model)
    if not usable:
        print(f"使えません: {why}")
        return 1

    rows = [json.loads(line) for line in PROBE.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    got_total = want_total = 0
    records: list[dict] = []
    seconds: list[float] = []

    for row in rows:
        png = (IMAGES / row["image"]).read_bytes()
        frame = gamewatch.Frame(png=png, width=0, height=0, captured_at=time.time())
        sighting = gamewatch.describe(frame, model=model)
        found = read_facts(sighting.text, row["facts"])
        missed = [f for f in row["facts"] if f not in found]
        got_total += len(found)
        want_total += len(row["facts"])
        seconds.append(sighting.seconds)
        records.append({
            "id": row["id"], "scene": row["scene"],
            # **壊れていたかを残す。** 0/24 が「読めない」なのか
            # 「モデルが壊れていた」なのかは、これが無いと分からない
            # (2026-09-11 に実機で壊れ、板に 0/24 が残った)。
            "broken": sighting.broken,
            "found": len(found), "want": len(row["facts"]),
            "missed": " / ".join(missed), "seconds": sighting.seconds,
            "said": sighting.text.replace("\n", " ")[:400], "model": model,
        })
        if not args.quiet:
            mark = "OK " if not missed else "NG "
            print(f"  {mark}{row['id']} {row['scene']:8s} "
                  f"{len(found)}/{len(row['facts'])}  {sighting.seconds:4.1f}秒")
            if missed:
                print(f"       読めなかった: {' / '.join(missed)}")

    pct = 100 * got_total / want_total if want_total else 0
    print(f"\n=== {model} ===")
    print(f"  読めた {got_total}/{want_total} ({pct:.0f}%)  "
          f"中央値 {sorted(seconds)[len(seconds) // 2]:.1f}秒")
    broken = sum(1 for r in records if r["broken"])
    if broken:
        # **壊れた回の点を実力として読ませない。**
        print(f"  **{broken}/{len(records)} 回で出力が壊れていた。**"
              "この点は読み取りの実力ではない")
        print("  (視覚モデルを降ろしてから測り直すこと)")
    print("  **合成画面。** 実際のゲームの絵で同じ成績が出る保証はない")

    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS / f"gameprobe-{model.replace(':', '-')}_{stamp}.csv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"  CSV: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
