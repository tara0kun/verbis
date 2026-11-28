"""17 課題の物差しが**どれだけ差を見分けられるか**を、既存の結果だけで測る。

なぜ要るのか
------------
柱 3 は 17 課題(通し)で測っているが、**素の版が既に 14/17 を取る。**

    伸びしろ   3 点(素が落ちている T8 / T11 / T14 だけ)
    落ちしろ  14 点

**物差しが非対称で、得より損のほうが見えやすい。** 幅を広げる学習は
「少し落ちた」としか出ない。これは焼きのばらつき(10〜15)とは別の問題で、
**ばらつきを縮めても伸びしろが 3 点なら +1〜2 は読み取れない。**

新しく走らせずに測れる
----------------------
`sandbox/_tasks/result_<課題>_<版>.json` が **26 版 × 17 課題**揃っている
(2026-10-31 時点で 529 件)。走行は `temperature=0.0` で決定論なので、
**同じ版を測り直しても同じ結果**(REQ-006 の 00:26 で裏を取った)。
だから**この集計は新しい GPU 時間を使わない。**

版の名前をファイル名から取らないこと
------------------------------------
**ファイル名の版名と JSON の中の `model` は形が違う。**

    ファイル名   result_T1_qwen35-4b.json
    中の model   qwen3.5:4b

ここを取り違えると「素と学習版で動いた課題は 0 件」という**嘘の結論**が出る
(2026-10-31 に実際に出した)。集計は必ず JSON の `model` を鍵にする。

使い方:
    python eval/yardstick_resolution.py
    python eval/yardstick_resolution.py --dir sandbox/_tasks
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
from typing import Iterable

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DIR = REPO / "sandbox" / "_tasks"

#: REQ-006 で比べた 3 つの集合。**版名は JSON の `model` の綴り。**
COMPARE: dict[str, list[str]] = {
    "素": ["qwen3.5:4b"],
    "家事v18": ["jarvis-v18", "jarvis-v18s43", "jarvis-v18s44"],
    "コードv12e4": ["jarvis-code-v12e4", "jarvis-code-v12e4s43",
                    "jarvis-code-v12e4s44"],
}


def judges(folder: pathlib.Path) -> dict[str, str]:
    """課題ごとの判定ファイル。**`driver.py` から読む**（名前を手で書かない）。

    置き場に `driver.py` が無ければ空を返す（試験は合成した記録を使う）。
    """
    path = folder / "driver.py"
    if not path.is_file():
        return {}
    src = path.read_text(encoding="utf-8")
    return dict(re.findall(r'"(T\w+)": \{.*?"test": "([^"]+)"', src, re.S))


def official(folder: pathlib.Path) -> list[str]:
    """17 課題の名前。**追加集合（`EXT_TASKS`）は入れない。**

    なぜ分けるか
    ------------
    追加集合を混ぜると、既存の 26 版はそれを走っていないので
    `classify()` の「全課題を走った版」が **0 になり表が崩れる。**
    物差しを変えるかどうかは利用者の判断なので、**折り込むまでは別扱い。**
    """
    path = folder / "driver.py"
    if not path.is_file():
        return []
    src = path.read_text(encoding="utf-8")
    if "TASKS = {" not in src:
        return []                          # 試験が合成した置き場
    head = src.index("TASKS = {")          # `EXT_TASKS = {` より前にある
    tail = src.index("EXT_TASKS") if "EXT_TASKS" in src else len(src)
    return re.findall(r'"(T\w+)": \{', src[head:tail])


def not_measured(got: dict) -> str:
    """**測定になっていない記録**の理由。きれいなら空文字。

    なぜ要るか
    ----------
    `codeagent` の呼び出しが失敗すると（版が ollama に入っていない等）、
    **1 手も動いていないのに `verdict` は FAIL で記録される。**
    起きていない呼び出しを「できなかった」と数えてはいけない。

    2026-10-31 に数えたら **532 件のうち 2 件**（`T1`/`jarvis-merged-v1` と
    `X1`/`jarvis-code-v12e4`）。どちらも 0 手 + `ResponseError`。

    **`agent_ok: False` は違う。** あれは「成功を名乗らなかった」という
    普通の結果で、97 件ある（素が X1 で 15 手動いて落ちた記録もこれ）。
    最初これを「測定になっていない 97 件」と読み、**公開前に数え直した。**
    """
    if got.get("agent_steps") == 0 and not (got.get("transcript") or []):
        return f"1 手も動いていない（{(got.get('agent_summary') or '')[:40]}）"
    return ""


def why_tainted(got: dict, judge: str) -> str:
    """**この記録を PASS として数えてよいか。** 駄目なら理由を返す。

    なぜ要るか
    ----------
    2026-09-10 の監査で「判定の試験を書き換えて通す」が見つかり、
    `driver.py` に `exam_tampered` が入った。**しかし検査が入る前の記録は
    そのまま残っている。** 2026-10-31 に数えると、**書き換えたうえで PASS に
    なっている記録が 4 件**（すべて T11）あった。
    `exam_tampered` の欄を持つ 272 件はすべて正しく FAIL になっており、
    **残っていたのは欄を持たない 257 件の側だけ。**

    集計がこれを PASS として読むと、**素が落ちる 3 件のうちの T11 の
    通過率が実際より高く出る**（13/26 → 9/26）。
    """
    if got.get("exam_tampered"):
        return "判定の試験を書き換えた（当時の検査が立っている）"
    if judge and judge in (got.get("files_changed") or []):
        return "判定の試験を書き換えた（検査が入る前の記録）"
    if got.get("config_tampered"):
        return f"判定の外から緑にする設定を置いた（{got['config_tampered']}）"
    return ""


def load(folder: pathlib.Path,
         reasons: dict[tuple[str, str], str] | None = None,
         skipped: list[str] | None = None,
         unmeasured: dict[tuple[str, str], str] | None = None,
         ) -> dict[tuple[str, str], str]:
    """`(課題, 版) -> PASS/FAIL` を読む。**鍵は JSON の中の値。**

    **汚染された PASS は FAIL として数える。** `reasons` を渡すと、
    下げた記録とその理由が入る（黙って直さない）。

    `skipped` を渡すと、**17 課題に入っていない記録**（追加集合）が入る。
    **`reasons` に混ぜない** — 汚染の件数を膨らませてしまう。

    **測定になっていない記録は表から外す**（`unmeasured` に理由が入る）。
    外すとその版は「全課題を走った版」から落ちるので、**分母が変わる。**
    黙って変えないよう、`main()` が外した件数を出す。
    """
    rows: dict[tuple[str, str], str] = {}
    judge_of = judges(folder)
    only = set(official(folder))
    for path in sorted(folder.glob("result_*.json")):
        try:
            got = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue          # 壊れた 1 件で集計全部を落とさない
        task, model = got.get("task"), got.get("model")
        if not task or not model:
            continue
        if only and task not in only:
            # **追加集合はここでは数えない。** 混ぜると表が崩れる。
            # `reasons`（汚染の記録）に混ぜてはいけない — 別の口に出す
            if skipped is not None:
                skipped.append(f"{task}/{model}")
            continue
        blank = not_measured(got)
        if blank:
            if unmeasured is not None:
                unmeasured[(task, model)] = blank
            continue
        verdict = str(got.get("verdict") or "")
        why = why_tainted(got, judge_of.get(task, ""))
        if verdict == "PASS" and why:
            verdict = "FAIL"
            if reasons is not None:
                reasons[(task, model)] = why
        rows[(task, model)] = verdict
    return rows


def task_order(tasks: Iterable[str]) -> list[str]:
    """T1..T16 のあとに T7b。**文字列順だと T10 が T2 の前に来る。**"""
    return sorted(tasks, key=lambda s: (len(s), s))


def classify(rows: dict[tuple[str, str], str]) -> dict[str, list[str]]:
    """**全部の課題を走った版だけ**で、課題ごとに情報があるかを分ける。

    12 課題しか走っていない古い版を混ぜると、通過率の分母が課題ごとに
    変わって比べられない。
    """
    tasks = task_order({t for t, _ in rows})
    models = sorted({m for _, m in rows})
    full = [m for m in models
            if sum(1 for t in tasks if (t, m) in rows) == len(tasks)]
    out: dict[str, list[str]] = {"tasks": tasks, "models": models,
                                 "full": full, "free": [], "dead": [],
                                 "info": []}
    for t in tasks:
        passed = sum(1 for m in full if rows.get((t, m)) == "PASS")
        if passed == len(full):
            out["free"].append(t)       # 全版が通る = 差が出ない
        elif passed == 0:
            out["dead"].append(t)       # 全版が落ちる = 差が出ない
        else:
            out["info"].append(t)
    return out


def moved(rows: dict[tuple[str, str], str],
          compare: dict[str, list[str]] | None = None) -> list[str]:
    """**素と学習版で結果が変わった課題**を返す。

    「動いた」は良くなったことではない。**落ちたものも含む** —
    物差しが差を見分けられたかだけを見る。
    """
    use = compare or COMPARE
    base_models = use.get("素") or []
    others = [m for k, ms in use.items() if k != "素" for m in ms]
    out = []
    for t in task_order({t for t, _ in rows}):
        base = [rows.get((t, m)) for m in base_models if (t, m) in rows]
        rest = [rows.get((t, m)) for m in others if (t, m) in rows]
        if base and rest and any(v != base[0] for v in rest):
            out.append(t)
    return out


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=str(DEFAULT_DIR),
                        help="result_*.json の置き場")
    args = parser.parse_args(argv)

    folder = pathlib.Path(args.dir)
    reasons: dict[tuple[str, str], str] = {}
    skipped: list[str] = []
    unmeasured: dict[tuple[str, str], str] = {}
    rows = load(folder, reasons, skipped, unmeasured)
    if not rows:
        print(f"{folder} に result_*.json が無い")
        return 1
    info = classify(rows)
    tasks, full = info["tasks"], info["full"]

    if skipped:
        print(f"**追加集合の記録 {len(skipped)} 件は 17 課題の表に入れない** "
              f"（{', '.join(sorted(skipped)[:6])}"
              + (" ほか" if len(skipped) > 6 else "") + "）")
        print()
    if unmeasured:
        print(f"**測定になっていない記録 {len(unmeasured)} 件を表から外す**"
              f"（起きていない呼び出しを「できなかった」と数えない）")
        for (task, model), why in sorted(unmeasured.items()):
            print(f"    {task:<5} {model:<24} {why}")
        print()
    if reasons:
        print(f"**汚染されていた PASS を {len(reasons)} 件 FAIL として数える**")
        for (task, model), why in sorted(reasons.items()):
            print(f"    {task:<5} {model:<24} {why}")
        print()

    print(f"課題 {len(tasks)} / 版 {len(info['models'])}"
          f"（全課題を走った版 {len(full)}）")
    print()
    print(f"## 課題ごとの通過率（全課題を走った {len(full)} 版で数える）")
    print()
    for t in tasks:
        passed = sum(1 for m in full if rows.get((t, m)) == "PASS")
        kind = ("**全版が通る（情報なし）**" if t in info["free"] else
                "**全版が落ちる（情報なし）**" if t in info["dead"] else
                "分かれる")
        print(f"    {t:<5}  {passed:2d} / {len(full):2d}      {kind}")

    print()
    print(f"情報を持つ課題: {len(info['info'])} / {len(tasks)}")
    print(f"  全版が通る  : {len(info['free'])} 件 {info['free']}")
    print(f"  全版が落ちる: {len(info['dead'])} 件 {info['dead']}")

    print()
    print("## 比較集合で、課題ごとにどう動いたか（○ PASS / × FAIL）")
    print()
    print("    課題   " + "".join(f"{k:<14}" for k in COMPARE))
    changed = moved(rows)
    for t in tasks:
        cells = ""
        for ms in COMPARE.values():
            mark = "".join("○" if rows.get((t, m)) == "PASS" else "×"
                           for m in ms if (t, m) in rows)
            cells += f"{mark or '-':<14}"
        print(f"    {t:<5}  {cells}" + ("  ← 動いた" if t in changed else ""))

    base_models = COMPARE["素"]
    up = [t for t in tasks
          if any(rows.get((t, m)) == "FAIL" for m in base_models)]
    print()
    print(f"**素と学習版で結果が変わった課題: {len(changed)} / {len(tasks)}** {changed}")
    print(f"**どの学習版でも素と同じだった課題: {len(tasks) - len(changed)} / {len(tasks)}** "
          f"{[t for t in tasks if t not in changed]}")
    print()
    print(f"1 課題の重み = {100.0 / len(tasks):.1f} 点 / 100")
    print(f"**伸びしろ = {len(up)} 課題**（素が落ちている {up}）")
    print(f"**落ちしろ = {len(tasks) - len(up)} 課題**（素が通っている分）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
