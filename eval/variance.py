"""同一条件の複数 run から、評価ハーネスのノイズ水準を推定する。

temperature 0 でも GPU の浮動小数点の畳み込み順序などにより出力は完全決定的にならない。
学習前後を比較するとき、何点の差までがノイズかを知らないと、
実際には何も改善していない LoRA を「効いた」と誤判定する。

B3 の誤り駆動ループで「改善した」と言う前に、必ずこの幅を超えているかを確認すること。

使い方:
    python eval/variance.py eval/results/qwen3.5-4b_*.csv
    python eval/variance.py --same-config eval/results/a.csv eval/results/b.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import pathlib
import statistics
import sys


def truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("true", "1", "yes")


def load(path: pathlib.Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig") as fh:
        return {row["id"]: row for row in csv.DictReader(fh)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csvs", nargs="+", help="同一条件で流した結果 CSV を2つ以上")
    args = parser.parse_args(argv)

    paths = [pathlib.Path(p) for p in args.csvs]
    if len(paths) < 2:
        print("2つ以上の CSV が必要", file=sys.stderr)
        return 1

    runs = [load(p) for p in paths]
    ids = sorted(set(runs[0]) & set.intersection(*(set(r) for r in runs)))
    if not ids:
        print("共通の id がない", file=sys.stderr)
        return 1

    totals = [sum(truthy(r[i].get("passed")) for i in ids) for r in runs]
    print(f"対象 {len(ids)} 問 / run {len(runs)} 本\n")
    print("=== 各 run の合格数 ===")
    for path, total in zip(paths, totals, strict=True):
        print(f"  {total:>3}/{len(ids)}  ({total / len(ids) * 100:.0f}%)  {path.name}")
    spread = max(totals) - min(totals)
    print(f"\n  最大差: {spread} 問 ({spread / len(ids) * 100:.1f} ポイント)")
    if len(totals) > 2:
        print(f"  標準偏差: {statistics.stdev(totals):.2f} 問")

    # 何問が run 間で判定を変えたか(不安定な問題の総数)。
    unstable = [i for i in ids if len({truthy(r[i].get("passed")) for r in runs}) > 1]
    print(f"\n=== 判定が run 間で揺れた問題: {len(unstable)}/{len(ids)} ===")
    for i in unstable:
        verdicts = "".join("o" if truthy(r[i].get("passed")) else "x" for r in runs)
        tools = {r[i].get("tool_called") or "なし" for r in runs}
        note = f"  ツール揺れ: {' / '.join(sorted(tools))}" if len(tools) > 1 else ""
        print(f"  {i} [{verdicts}] {runs[0][i].get('category', '')}{note}")

    # ペアごとの一致率。
    agreements = []
    for a, b in itertools.combinations(runs, 2):
        agree = sum(truthy(a[i].get("passed")) == truthy(b[i].get("passed")) for i in ids)
        agreements.append(agree / len(ids))
    print(f"\n=== run 間の判定一致率 ===")
    print(f"  平均 {statistics.mean(agreements) * 100:.1f}%  (最低 {min(agreements) * 100:.1f}%)")

    print("\n=== 判定 ===")
    if spread == 0 and not unstable:
        print("  同一条件の run はすべて一致した。このハーネスは決定的とみなしてよい。")
        print("  したがって run 間に差が出たときは、ノイズではなく")
        print("  モデル・SYSTEM_PROMPT・tool schema のいずれかが変わったことを意味する。")
        print("  注意: tool description を1つ書き換えるだけでプレフィックス全体が変わり、")
        print("        無関係なケースの判定まで動く。変更は1度に1つだけにして毎回流し直すこと。")
    else:
        print(f"  同一条件でも {len(unstable)} 問が揺れ、合格数は最大 {spread} 問ぶれた。")
        print(f"  学習前後の比較で「改善した」と言うには、{max(spread * 2, 2)} 問以上動く必要がある。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
