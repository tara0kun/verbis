"""2 つの評価結果 CSV を突き合わせ、何がどう変わったかを出す。

Track B の中核となる道具。学習前後、あるいは設定変更の前後で
「本当に良くなったのか」を判定するために使う。

このハーネスは temperature 0 で**ほぼ**決定的だが、完全ではない。

実測(2026-08-24、同じコード・同じモデルで 5 回):

    67 / 67 / 66 / 67 / 67

4 回は完全一致したが、1 回だけ g018 が 1 トークン分岐した。

    「光合成は…糖類と酸素を出します」 → 合格
    「光合成は…糖類を出します」       → 必須語なしで不合格

GPU の浮動小数点は畳み込み順序で結果が変わりうるし、Ollama は
空き VRAM に応じて GPU と CPU への層の割り振りを変える。
temperature 0 でも出力がビット単位で再現するとは限らない。

**したがって ±1 問はノイズとして扱う。** 差が意味を持つのは 3 問以上から。
さらに、量子化方式が違うと 7% のケースが入れ替わる
(bitsandbytes nf4 対 Ollama q4_K_M で判定一致率 93%)ので、
**違うバックエンドで測ったもの同士は 5 問以下の差を比較できない**。
逆に言えば、tool description を 1 箇所書き換えるだけでプレフィックス全体が動き、
無関係なケースの判定まで変わる。変更は 1 度に 1 つだけにすること。

使い方:
    python eval/compare.py before.csv after.csv
    python eval/compare.py before.csv after.csv --case g039   # 個別ケースを見る
    python eval/compare.py before.csv after.csv --show-text   # 応答本文も出す
"""

from __future__ import annotations

import argparse
import collections
import csv
import pathlib
import sys


def truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("true", "1", "yes")


def load(path: pathlib.Path) -> dict[str, dict[str, str]]:
    # utf-8-sig にするのは、Excel で開いて保存し直した CSV に BOM が付くため。
    with path.open(encoding="utf-8-sig") as fh:
        return {row["id"]: row for row in csv.DictReader(fh)}


def summarize(rows: dict[str, dict[str, str]]) -> dict[str, tuple[int, int]]:
    """カテゴリ別の (合格数, 総数) を返す。"""
    acc: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for row in rows.values():
        cat = row.get("category", "?")
        acc[cat][1] += 1
        acc[cat][0] += int(truthy(row.get("passed")))
    return {k: (v[0], v[1]) for k, v in acc.items()}


def fail_reason(row: dict[str, str]) -> str:
    """不合格の型を短く言い表す。"""
    parts = []
    expected = row.get("expected_tool") or ""
    called = row.get("tool_called") or ""
    if not truthy(row.get("tool_match")):
        if expected and not called:
            parts.append("ツール未起動")
        elif not expected and called:
            parts.append(f"ツール誤起動({called})")
        else:
            parts.append(f"ツール誤選択({called})")
    if not truthy(row.get("style_ok")):
        parts.append(f"スタイル({row.get('violations', '')})")
    if not truthy(row.get("must_include_ok")):
        parts.append("必須語なし")
    if not truthy(row.get("must_not_include_ok")):
        parts.append("禁止語あり")
    return " + ".join(parts) if parts else "不明"


def show_case(before: dict, after: dict, case_id: str) -> None:
    for label, data in (("before", before), ("after", after)):
        row = data.get(case_id)
        if row is None:
            print(f"--- {label}: {case_id} は無い")
            continue
        mark = "合格" if truthy(row.get("passed")) else "不合格"
        print(f"--- {label} [{case_id}] {mark}")
        print(f"    発話 : {row.get('user', '')}")
        print(f"    ツール: {row.get('tool_called') or 'なし'} (期待 {row.get('expected_tool') or 'なし'})")
        print(f"    応答 : {(row.get('response') or '')[:200]}")
        if not truthy(row.get("passed")):
            print(f"    理由 : {fail_reason(row)}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--case", help="この id のケースだけ詳しく見る")
    parser.add_argument("--show-text", action="store_true", help="変化したケースの応答本文も出す")
    args = parser.parse_args(argv)

    before = load(pathlib.Path(args.before))
    after = load(pathlib.Path(args.after))

    if args.case:
        show_case(before, after, args.case)
        return 0

    ids = sorted(set(before) & set(after))
    if not ids:
        print("共通の id が無い", file=sys.stderr)
        return 1

    b_total = sum(truthy(before[i].get("passed")) for i in ids)
    a_total = sum(truthy(after[i].get("passed")) for i in ids)
    delta = a_total - b_total

    print(f"before: {pathlib.Path(args.before).name}")
    print(f"after : {pathlib.Path(args.after).name}\n")
    print(f"総合  {b_total}/{len(ids)} -> {a_total}/{len(ids)}  ({delta:+d})\n")

    b_cat, a_cat = summarize(before), summarize(after)
    print(f"{'カテゴリ':<16} {'before':>10} {'after':>10} {'差':>6}")
    print("-" * 46)
    for cat in sorted(set(b_cat) | set(a_cat)):
        bp, bn = b_cat.get(cat, (0, 0))
        ap, an = a_cat.get(cat, (0, 0))
        d = ap - bp
        flag = "" if d == 0 else ("  ↑" if d > 0 else "  ↓")
        print(f"{cat:<16} {f'{bp}/{bn}':>10} {f'{ap}/{an}':>10} {d:>+6}{flag}")

    improved = [i for i in ids if not truthy(before[i].get("passed")) and truthy(after[i].get("passed"))]
    regressed = [i for i in ids if truthy(before[i].get("passed")) and not truthy(after[i].get("passed"))]
    same = len(ids) - len(improved) - len(regressed)

    print(f"\n改善 {len(improved)} 件 / 後退 {len(regressed)} 件 / 変化なし {same} 件"
          f" (判定一致率 {same / len(ids) * 100:.0f}%)")

    if improved:
        print(f"\n=== 改善 ===")
        for i in improved:
            print(f"  {i} [{after[i].get('category')}] {after[i].get('user', '')}")
            print(f"     直った理由: {fail_reason(before[i])} が解消")
            if args.show_text:
                print(f"     before: {(before[i].get('response') or '')[:90]}")
                print(f"     after : {(after[i].get('response') or '')[:90]}")

    if regressed:
        print(f"\n=== 後退(ここを必ず見る)===")
        for i in regressed:
            print(f"  {i} [{after[i].get('category')}] {after[i].get('user', '')}")
            print(f"     壊れ方: {fail_reason(after[i])}")
            if args.show_text:
                print(f"     before: {(before[i].get('response') or '')[:90]}")
                print(f"     after : {(after[i].get('response') or '')[:90]}")

    # ツール選択の変化は、人格を強めた副作用が最も出やすいところ。
    tool_changed = [
        (i, before[i].get("tool_called") or "なし", after[i].get("tool_called") or "なし")
        for i in ids
        if (before[i].get("tool_called") or "") != (after[i].get("tool_called") or "")
    ]
    if tool_changed:
        print(f"\n=== ツール選択が変わった {len(tool_changed)} 件 ===")
        for i, bt, at in tool_changed:
            expected = after[i].get("expected_tool") or "なし"
            verdict = "OK" if at == expected else "NG"
            print(f"  [{verdict}] {i}: {bt} -> {at} (期待 {expected})")

    # 文数はスタイル規約の中心であり、LoRA が最初に効く指標。
    def mean_sentences(rows: dict[str, dict[str, str]]) -> float:
        vals = [float(rows[i].get("sentences") or 0) for i in ids]
        return sum(vals) / len(vals) if vals else 0.0

    print(f"\n平均文数 {mean_sentences(before):.2f} -> {mean_sentences(after):.2f} (規約は3文以内)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
