"""採れた軌跡を学習データに直す。**想像ではなく実際に通った列を使う。**

なぜこの形か
------------
`codetools` の v1〜v7 は軌跡を**想像して**書いていた。その結果
`replace_in_file` の直後 20 回中 18 回が `run_tests` という癖が入り、
「1 ファイル 1 箇所直したらテストへ行く」モデルができた。
素の qwen3.5:4b(17 課題 14/17)より弱い。

ここでは `train/harvest.py` が集めた**pytest が通った軌跡**だけを使う。
判定は機械なので、良し悪しを私が決めていない。

何を残すか
----------
- **同じ道は 1 本だけ。** 温度を上げても同じ列が何度も出る(86 本中 23 本が
  ユニークだった)。重複を入れても情報が増えない
- **課題ごとに上限を置く。** 易しい課題ほどたくさん通るので、
  そのままでは易しい形に偏る(H1 は 12 本、H7 は 2 本だった)
- **空回りした軌跡は順位を下げる(捨てない)。** 差し戻しを受けた列は
  きれいな列の後ろに回す。一律に捨てたら H7(改名)と H8(引数追加)が
  1 本も残らなかった。素のモデルはこの 2 つを押し返されて初めて直しており、
  **いちばん教えたい形の手本がゼロになる**
- 短い手書きの行(断り・雑談・検索・名指し)は `codetools` から引き継ぐ。
  **これらは軌跡ではないので想像の問題が無い**(1 手で完結する)
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train"))

#: 1 課題から採る上限。易しい形に偏らせない。
PER_TASK: int = 4

#: 空回りの印。これが結果に出た軌跡は手本にしない。
FLAIL_MARKS: tuple[str, ...] = ("まだ完了にできません", "この呼び出しは")


def signature(row: dict) -> tuple:
    """道具の呼び方だけを見た指紋。**同じ道は 1 本だけ残すため。**"""
    return tuple(
        (c["function"]["name"],
         json.dumps(c["function"].get("arguments", {}), sort_keys=True,
                    ensure_ascii=False))
        for m in row["messages"] for c in (m.get("tool_calls") or [])
    )


def tampered(row: dict) -> bool:
    """**判定するテストを書き換えていないか。**

    2026-09-10 の監査で、採れた 101 本のうち 2 本が試験そのものを
    書き換えて通していた。手本にすると「通らないならテストを直す」を教える。
    採取側でも弾くようにしたが、既に採れている分はここで落とす。
    """
    for message in row["messages"]:
        for call_ in message.get("tool_calls") or []:
            if call_["function"]["name"] not in ("replace_in_file", "write_file"):
                continue
            path = call_["function"]["arguments"].get("path", "")
            if pathlib.PurePosixPath(path.replace(chr(92), "/")).name.startswith("test_"):
                return True
    return False


def flailed(row: dict) -> bool:
    """差し戻しや繰り返しの注意を受けているか。"""
    for message in row["messages"]:
        if message.get("role") != "tool":
            continue
        text = message.get("content") or ""
        if any(mark in text for mark in FLAIL_MARKS):
            return True
    return False


def clean(row: dict) -> list[dict]:
    """学習形式に直す。**system は落とす**(焼くときに profile が付ける)。"""
    out: list[dict] = []
    for message in row["messages"]:
        role = message.get("role")
        if role == "system":
            continue
        if role == "assistant":
            calls = message.get("tool_calls") or []
            entry: dict = {"role": "assistant", "content": message.get("content") or ""}
            if calls:
                entry["tool_calls"] = [
                    {"function": {"name": c["function"]["name"],
                                  "arguments": c["function"].get("arguments", {})}}
                    for c in calls
                ]
            out.append(entry)
        elif role == "tool":
            out.append({"role": "tool",
                        "tool_name": message.get("tool_name") or "",
                        "content": message.get("content") or ""})
        elif role == "user":
            out.append({"role": "user", "content": message.get("content") or ""})
    return out


def pick(rows: list[dict], per_task: int) -> list[dict]:
    """課題ごとに、**別の道**を選ぶ。きれいなものを先に。

    差し戻しを受けた軌跡を一律に捨てると、H7(改名)と H8(引数追加)が
    1 本も残らない。素のモデルはこの 2 つを**押し返されて初めて**直している。
    **いちばん教えたい形の手本がゼロになる**ので、順位を下げるだけにする。
    立て直しそのものは学ぶ価値のある形でもある。
    """
    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)

    chosen: list[dict] = []
    for task in sorted(by_task, key=lambda t: (len(t), t)):
        seen: set[tuple] = set()
        # (空回りしたか, 周回数) の順。**きれいで短いものから。**
        for row in sorted(by_task[task], key=lambda r: (flailed(r), r["turns"])):
            if row.get("truncated") or tampered(row):
                continue
            # **道具を 1 つも呼ばない軌跡は手本にならない。**
            # 「触らないのが正解」の課題では、何もせず終えても判定は通る
            # (T5 で踏んだのと同じ形)。読んで答える軌跡だけを採る。
            if not signature(row):
                continue
            sig = signature(row)
            if sig in seen:
                continue
            seen.add(sig)
            chosen.append(row)
            if len(seen) >= per_task:
                break
    return chosen


def main(argv: list[str] | None = None) -> int:
    """採れた軌跡を選んで学習データに直す。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", nargs="+",
                        default=[str(REPO / "train" / "data" / "harvest_raw.jsonl")])
    parser.add_argument("--per-task", type=int, default=PER_TASK)
    parser.add_argument("--out", default=str(REPO / "train" / "data" / "codetools_v8.jsonl"))
    args = parser.parse_args(argv)

    rows: list[dict] = []
    for path in args.raw:
        p = pathlib.Path(path)
        if not p.is_file():
            print(f"  {p} が無い")
            continue
        rows += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    if not rows:
        raise SystemExit("採れた軌跡が無い")

    chosen = pick(rows, args.per_task)

    # 短い手書きの行を引き継ぐ。**軌跡ではないので想像の問題が無い。**
    import make_codetools as mk

    keep = [r for r in mk.ROWS
            if r["category"] in ("code_refuse", "code_chat", "code_find",
                                 "code_named", "code_target")]

    out_rows: list[dict] = [{"category": r["category"], "messages": r["messages"]}
                            for r in keep]
    for row in chosen:
        out_rows.append({"category": "code_real", "messages": clean(row)})

    out_path = pathlib.Path(args.out)
    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in out_rows),
        encoding="utf-8",
    )

    counts = collections.Counter(r["category"] for r in out_rows)
    by_task = collections.Counter(r["task"] for r in chosen)
    print(f"{out_path.name}: {len(out_rows)} 件")
    for name, n in sorted(counts.items()):
        print(f"  {n:3d}  {name}")
    print(f"\n採った軌跡 {len(chosen)} 本(生 {len(rows)} 本から)")
    print("  " + "  ".join(f"{t}:{n}" for t, n in
                           sorted(by_task.items(), key=lambda kv: int(kv[0][1:]))))
    turns = collections.Counter(r["turns"] for r in chosen)
    print(f"  周回数 {dict(sorted(turns.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
