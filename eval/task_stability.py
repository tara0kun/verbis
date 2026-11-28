"""12 課題の**分解能**を測る。版を比べる前に、物差しの揺らぎを見る。

なぜ要るか
----------
2026-09-08 に `codetools` の v3 / v4 / v5 を種 42 で 1 本ずつ焼き、
12 課題の結果が 5 課題で入れ替わったのを見て、**版の違いのせいだと
書いた**(「write_file の手本を足したら T10 が直った」)。

同じデータを種だけ変えて焼いた 3 本を突き合わせると、**同じことが起きる。**

    codetools_v3   種 42/43/44 で 4/12 が割れる(T7b T8 T10 T11)
    家事版 v18     種 42/43/44 で 5/12 が割れる(T6 T7 T7b T8 T11)

**データが 1 バイトも違わなくても、12 課題中 7〜10 しか一致しない。**
入れ替わった 5 課題のうち 3 つは、種を変えただけでも割れる課題だった。
つまり**版の話ではなかった。**

したがって
----------
- **1 項目ごとの当たり外れから因果を語らない。** 語れる分解能が無い
- 合計だけを、しかも**帯で**見る。帯の幅(1)は版どうしの差と同じ大きさ
- 課題を増やさない限りこれは改善しない。**12 問は少なすぎる**

52 問のほうは 4 倍ましである
---------------------------
同じことを `eval/results/codeprobe-*.csv` で数えると、

    12 課題   種だけで割れる  4〜5 / 12  (33〜42%)
    52 問     種だけで割れる  4〜7 / 52  ( 8〜13%)

しかも**割れる場所が偏っている。** `codetools_v3` で割れた 4 問は
cp029 cp030 cp033 cp034 で、すべて「聞かれただけでは書かない」群だった。
「名指しされた場所へ行く」(cp001〜cp010)は 1 問も割れない。

したがって**群ごとに信用度が違う。** 名指しの群が 10/10 から 7/10 へ
落ちたのは信号だが、聞かれただけの群が 3/6 から 6/6 になったのは
**揺らぎの巣の中**なので、直った証拠にはならない。

使い方
------
    python eval/task_stability.py            # 12 課題と 52 問の両方
    python eval/task_stability.py --family jarvis-code-v5e4 jarvis-code-v5e4s43 ...

`sandbox/_tasks/result_*.json` と `eval/results/codeprobe-*.csv` を
読むだけで、モデルは動かさない。
"""

from __future__ import annotations

import argparse
import collections
import csv
import itertools
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
SP = REPO / "sandbox" / "_tasks"

def _tasks() -> list[str]:
    """課題の一覧は **driver から読む。**

    自前で持つと、課題を足したときに古い並びだけを見て
    「揺らぎはこれだけ」と言ってしまう。
    """
    sys.path.insert(0, str(SP))
    import driver

    return list(driver.TASKS)


TASKS: list[str] = _tasks()

#: 既定で見る族。同じ学習データを種だけ変えて焼いたもの同士。
DEFAULT_FAMILIES: dict[str, list[str]] = {
    "codetools_v3": ["jarvis-code-v3e4", "jarvis-code-v3e4s43", "jarvis-code-v3e4s44"],
    "家事版 v18": ["jarvis-v18", "jarvis-v18s43", "jarvis-v18s44"],
}


def verdicts(model: str) -> dict[str, str] | None:
    """1 本ぶんの合否。1 課題でも欠けていたら None。"""
    got: dict[str, str] = {}
    for task in TASKS:
        path = SP / f"result_{task}_{model}.json"
        if not path.is_file():
            return None
        got[task] = json.loads(path.read_text(encoding="utf-8"))["verdict"]
    return got


#: 52 問の結果の置き場。
RESULTS = REPO / "eval" / "results"


def probe_rows(model: str) -> dict[str, tuple[bool, str]] | None:
    """52 問の結果。設問 id -> (通ったか, 群)。**いちばん新しい 1 本を読む。**"""
    hits = sorted(RESULTS.glob(f"codeprobe-{model}_*.csv"))
    if not hits:
        return None
    with hits[-1].open(encoding="utf-8", newline="") as handle:
        return {
            row["id"]: (row["passed"] == "True", row["group"])
            for row in csv.DictReader(handle)
        }


def unstable_probe(models: list[str]) -> tuple[list[str], list[int], list[int],
                                               dict[str, int]]:
    """割れた設問・各本の合計・2 本ずつの一致数・群ごとの割れた数。"""
    rows = {m: probe_rows(m) for m in models}
    if any(v is None for v in rows.values()):
        return [], [], [], {}
    ids = list(next(iter(rows.values())))
    split = [i for i in ids if len({rows[m][i][0] for m in models}) > 1]
    totals = [sum(passed for passed, _ in rows[m].values()) for m in models]
    agree = [sum(rows[a][i][0] == rows[b][i][0] for i in ids)
             for a, b in itertools.combinations(models, 2)]
    by_group: dict[str, int] = collections.Counter(
        next(iter(rows.values()))[i][1] for i in split
    )
    return split, totals, agree, dict(by_group)


def unstable_tasks(models: list[str]) -> tuple[list[str], list[int], list[int]]:
    """割れた課題・各本の合計・2 本ずつの一致数を返す。"""
    rows = {m: verdicts(m) for m in models}
    if any(v is None for v in rows.values()):
        return [], [], []
    split = [t for t in TASKS if len({rows[m][t] for m in models}) > 1]
    totals = [sum(rows[m][t] == "PASS" for t in TASKS) for m in models]
    agree = [sum(rows[a][t] == rows[b][t] for t in TASKS)
             for a, b in itertools.combinations(models, 2)]
    return split, totals, agree


def main(argv: list[str] | None = None) -> int:
    """族ごとに、種だけ変えたときの割れ方を出す。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", nargs="+", default=None,
                        help="同じデータを種だけ変えて焼いた版を並べる")
    args = parser.parse_args(argv)

    families = ({"指定": args.family} if args.family else DEFAULT_FAMILIES)

    shaky: set[str] = set()
    missing = 0
    for label, models in families.items():
        split, totals, agree = unstable_tasks(models)
        if not totals:
            print(f"{label}: 結果がそろっていない({' '.join(models)})")
            missing += 1
            continue
        shaky |= set(split)
        print(f"{label}")
        print(f"  合計 {totals}   2 本ずつの一致 {agree} / {len(TASKS)}")
        print(f"  **種だけで割れた課題 {len(split)}/{len(TASKS)}**: "
              f"{' '.join(split) or 'なし'}")

    if shaky:
        print()
        print(f"どこかの族で割れる課題: {len(shaky)}/{len(TASKS)}  "
              f"{' '.join(t for t in TASKS if t in shaky)}")
        print("**この課題の合否から版の優劣を語らないこと。**")

    print()
    print("== 52 問(次の1手)")
    for label, models in families.items():
        split, totals, agree, by_group = unstable_probe(models)
        if not totals:
            print(f"{label}: 結果がそろっていない")
            continue
        n = len(probe_rows(models[0]) or {})
        print(f"{label}")
        print(f"  合計 {totals}   2 本ずつの一致 {agree} / {n}")
        print(f"  種だけで割れた設問 {len(split)}/{n}: {' '.join(split) or 'なし'}")
        for group, count in sorted(by_group.items(), key=lambda kv: -kv[1]):
            print(f"    {count:2d} 問  {group}")
        if by_group:
            print("  **上に出た群の増減は、揺らぎと区別がつかない。**")
    return 1 if missing == len(families) else 0


if __name__ == "__main__":
    sys.exit(main())
