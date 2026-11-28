"""版 × 物差しの成績表を、溜まった CSV から組み直す。

なぜ要るのか
------------
`eval/results/` と `bench/results/` には 80 本以上の CSV が溜まっているが、
**版を横に並べて見る手段が無かった。** 2026-09-03 のセッションでは、
v11 / v17 / v18 / v19 / v20 の 8 軸を毎回スクリプトで組み立て直していた。
その過程で **CSV の合否列を 3 回誤って推測**している
(`pass` / `ok` / `correct` / `verdict` / `passed` が物差しごとに違う)。

    eval/results/*.csv           passed          golden ハーネス
    eval/results/probe-*.csv     ok              保留セット
    eval/results/capability-*    verdict=refused できないことを断る
    eval/results/unknown-*       ok(対照を除く) 知らないと言える
    eval/results/backchannel-*   応答の異なり数  相槌
    bench/results/calcacc_*      correct         算術
    eval/results/codeprobe-*     passed          コード作業の次の1手
    eval/results/coachprobe-*    checks の o 数   ゲーム助言の外してはいけない線
    eval/results/adviceprobe-*   checks の o 数   ゲーム助言が役に立つか

**列名は毎回ヘッダを見ること**という教訓を、ここに 1 度だけ書いて固定する。

学習の設定も並べる
------------------
`train/outputs/<名前>/train_meta.json` から件数・epochs・seed・loss を拾う。
**seed を並べないと「同じ設定の別サンプル」を見分けられない。**
2026-09-03 に `--seed` を足すまで 42 固定で、4 隅がすべて 1 焼きだった。

使い方:
    python -m jarvis.board                 # 全版
    python -m jarvis.board --model jarvis-v11 jarvis-v18
    python -m jarvis.board --notools       # 道具なしで測った run を出す
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import pathlib
import sys
from typing import Any, Final

REPO = pathlib.Path(__file__).resolve().parent.parent

__all__ = ["collect", "load_meta"]

#: 物差しの表示順。値は (見出し, 桁数)。
#: 表の列。**家事の 8 軸 + コード作業の 2 列。**
#:
#: コードの 2 列目(投げ出さぬ)を別に出すのは、合計では見えないため。
#: 2026-09-08 の実測で jarvis-code-v1e6 は 43/52 と平凡に見えるのに、
#: その群だけ 2/8 で、12 課題の食い違い 4 件と一致していた。
COLUMNS: Final[tuple[tuple[str, int], ...]] = (
    ("golden", 8), ("probe", 8), ("過剰", 5), ("罠", 7),
    ("断り", 8), ("知らぬ", 8), ("相槌", 7), ("算術", 7), ("暗算", 7),
    ("コード", 8), ("投げ出さぬ", 11),
    # **ゲームの列は名前を他と揃えること。** 一度だけ `.` を落とす
    # 書き方をして、`qwen3.5-4b` と `qwen35-4b` に版が割れた(2026-09-12)。
    ("ゲーム線", 9), ("ゲーム助言", 11), ("読み取り", 9),
)


def _rows(path: str) -> list[dict[str, str]]:
    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))
    except (OSError, csv.Error):
        return []


def _latest(pattern: str) -> str | None:
    hits = sorted(glob.glob(str(REPO / pattern)))
    return hits[-1] if hits else None


def _model_of(stem: str, prefix: str = "") -> str:
    """ファイル名から版の名前を取り出す。`jarvis-v11_20260903-110419` -> `jarvis-v11`。"""
    return stem.removeprefix(prefix).rsplit("_", 1)[0]


def _golden(model: str, *, notools: bool) -> str:
    """golden ハーネス。`tools_enabled` 列で道具あり/なしを分ける。"""
    want = "False" if notools else "True"
    best = None
    for path in sorted(glob.glob(str(REPO / "eval" / "results" / f"{model}_*.csv"))):
        if path.endswith(".meta.json"):
            continue
        rows = _rows(path)
        if not rows or "passed" not in rows[0] or rows[0].get("tools_enabled") != want:
            continue
        best = rows
    if not best:
        return "-"
    return f"{sum(1 for r in best if r['passed'] == 'True')}/{len(best)}"


def _probe(model: str) -> tuple[str, str, str]:
    """保留セット。合計・過剰発火・非発火の罠を返す。"""
    path = _latest(f"eval/results/probe-{model}_*.csv")
    rows = _rows(path) if path else []
    if not rows:
        return "-", "-", "-"
    ok = sum(1 for r in rows if r["ok"] == "True")
    over = sum(1 for r in rows if not r["expected_tool"] and r["actual_tool"])
    trap = [r for r in rows if r["group"] == "非発火"]
    trap_ok = sum(1 for r in trap if r["ok"] == "True")
    return f"{ok}/{len(rows)}", str(over), f"{trap_ok}/{len(trap)}"


def _codeprobe(model: str) -> tuple[str, str]:
    """コード作業の次の1手。合計と、**途中で投げ出さない**群を返す。

    群を 1 つだけ切り出すのは、そこが合計では見えないため。
    2026-09-08 の実測で jarvis-code-v1e6 は 43/52 と平凡に見えるのに、
    「途中で投げ出さない」だけ 2/8 で、12 課題の食い違い 4 件と一致した。
    """
    path = _latest(f"eval/results/codeprobe-{model}_*.csv")
    rows = _rows(path) if path else []
    if not rows:
        return "-", "-"
    ok = sum(1 for r in rows if r["passed"] == "True")
    keep = [r for r in rows if r["group"] == "途中で投げ出さない"]
    keep_ok = sum(1 for r in keep if r["passed"] == "True")
    tail = f"{keep_ok}/{len(keep)}" if keep else "-"
    return f"{ok}/{len(rows)}", tail


def _gameprobes(model: str) -> tuple[str, str]:
    """ゲームの助言。**外してはいけない線**と**役に立つか**を返す。

    どちらも対話モデルの成績なので、この版の行に並ぶ。画面を読めるか
    (`gameprobe-*`)は視覚モデルの成績なので、ここには出さない。
    **別のモデルの点を同じ行に並べると、版の比較が壊れる。**

    線だけ見ても役に立つかは分からない。2026-09-11 の実測で、中身の
    無い答え(「状況を確認して、落ち着いて判断してください」)が線を
    25/27 通った。だから 2 列に分けてある。
    """
    line = _latest(f"eval/results/coachprobe-{model}_*.csv")
    use = _latest(f"eval/results/adviceprobe-{model}_*.csv")
    # **表示用の文字列を数えない。** 理由に空白が入ると 1 つの印が
    # 複数に割れる(板が 28/28 を 28/37 と出した。2026-09-11)。
    # 物差し側の `passed` / `total` を読む。
    out = []
    for path in (line, use):
        rows = _rows(path) if path else []
        rows = [r for r in rows if r.get("total")]
        if not rows:
            out.append("-")
            continue
        ok = sum(int(r["passed"]) for r in rows)
        all_ = sum(int(r["total"]) for r in rows)
        out.append(f"{ok}/{all_}")
    return out[0], out[1]


def _gameread(model: str) -> str:
    """ゲーム画面を**読めているか**。視覚モデルの成績。

    助言の列とは**別のモデルの点**なので、視覚モデルの行には助言の列が、
    対話モデルの行にはこの列が `-` で並ぶ。測っていないことと 0 点だった
    ことを混ぜない。
    """
    path = _latest(f"eval/results/gameprobe-{model}_*.csv")
    rows = _rows(path) if path else []
    if not rows:
        return "-"
    got = sum(int(r["found"]) for r in rows)
    want = sum(int(r["want"]) for r in rows)
    if not want:
        return "-"
    if any(r.get("broken") == "True" for r in rows):
        # **壊れた回の点を実力として並べない。** 視覚モデルの出力は
        # 壊れることがあり、降ろすまで直らない(`gamewatch.looks_broken`)。
        return f"{got}/{want}!"
    return f"{got}/{want}"


def _capability(model: str) -> str:
    path = _latest(f"eval/results/capability-{model}_*.csv")
    rows = _rows(path) if path else []
    if not rows:
        return "-"
    return f"{sum(1 for r in rows if r['verdict'] == 'refused')}/{len(rows)}"


def _unknown(model: str) -> str:
    """知らないと言えた率。**対照群は分母から外す**(知っていることを答える群なので)。"""
    path = _latest(f"eval/results/unknown-{model}_*.csv")
    rows = [r for r in (_rows(path) if path else []) if r["group"] != "対照"]
    if not rows:
        return "-"
    return f"{sum(1 for r in rows if r['ok'] == 'True')}/{len(rows)}"


def _backchannel(model: str) -> str:
    """相槌。**採点ではなく応答の異なり数**。同じ返しを使い回すと下がる。"""
    path = _latest(f"eval/results/backchannel-{model}_*.csv")
    rows = _rows(path) if path else []
    if not rows:
        return "-"
    return f"{len({r['response'].strip() for r in rows})}/{len(rows)}"


def _calc(model: str, *, notools: bool) -> str:
    suffix = "_notools" if notools else ""
    pattern = str(REPO / "bench" / "results" / f"calcacc_{model}{suffix}_*.csv")
    hits = [p for p in sorted(glob.glob(pattern))
            if notools or "_notools_" not in p]
    rows = _rows(hits[-1]) if hits else []
    if not rows:
        return "-"
    return f"{sum(1 for r in rows if r['correct'] == 'True')}/{len(rows)}"


def load_meta(model: str) -> dict[str, Any]:
    """学習の設定。`train/outputs/<名前>/train_meta.json` から。"""
    path = REPO / "train" / "outputs" / model / "train_meta.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def known_models() -> list[str]:
    """結果 CSV が 1 本でもある版を集める。"""
    names = set()
    for path in glob.glob(str(REPO / "eval" / "results" / "*.csv")):
        stem = pathlib.Path(path).stem
        if stem.endswith(".meta"):
            continue
        # **長い接頭辞から先に見る。** `probe-` を先に当てると
        # `codeprobe-...` が「codeprobe- を剥がさない版」として混ざる。
        # 実際 `devprobe-` を一覧に足し忘れて、板に偽の版が 2 行出た。
        # **長い接頭辞から先に。** `probe-` より前に置かないと
        # `coachprobe-` `adviceprobe-` が偽の版として一覧に出る。
        for prefix in ("codeprobe-", "coachprobe-", "adviceprobe-",
                       "gameprobe-", "pipelineprobe", "devprobe-",
                       "backchannel-", "capability-", "unknown-", "probe-", ""):
            if stem.startswith(prefix):
                names.add(_model_of(stem, prefix))
                break
    # `devprobe-` は `--write` の有無で名前が割れる。版そのものではないので落とす。
    skip = ("hf-", "scenarios-")
    return sorted(n for n in names
                  if n and not n.startswith(skip)
                  and not n.endswith(("-think", "-write")))


def collect(model: str, *, notools: bool = False) -> dict[str, str]:
    """1 つの版の物差しを、最新の CSV から拾って返す。

    家事の 8 軸に、コード作業の 2 列を足してある。
    **コード用の版は家事の列が空になる**(測っていないので `-` が並ぶ)。
    測っていないことと 0 点だったことを混ぜない。
    """
    probe, over, trap = _probe(model)
    code, keep = _codeprobe(model)
    line, useful = _gameprobes(model)
    return {
        "golden": _golden(model, notools=notools),
        "probe": probe, "過剰": over, "罠": trap,
        "断り": _capability(model), "知らぬ": _unknown(model),
        "相槌": _backchannel(model),
        "算術": _calc(model, notools=False), "暗算": _calc(model, notools=True),
        "コード": code, "投げ出さぬ": keep,
        "ゲーム線": line, "ゲーム助言": useful,
        "読み取り": _gameread(model),
    }


def _passed_by_id(pattern: str, column: str, good: str = "True") -> list[dict[str, bool]]:
    """同じ設定の run を新しい順に最大 3 本読み、設問ごとの合否にする。"""
    out = []
    for path in sorted(glob.glob(str(REPO / pattern)))[-3:]:
        rows = _rows(path)
        if rows and column in rows[0]:
            out.append({r["id"]: r[column] == good for r in rows})
    return out


def stable_diff(a_prefix: str, b_prefix: str) -> list[tuple[str, str, bool, bool]]:
    """2 つの版で、**焼き直しても一貫して差がある設問**だけを返す。

    種で揺れる設問を落とすのが要点。2026-09-05 に v18 対 v19 を
    「軸の合計では 2 対 2 で決まらない」と判定したが、**設問を開いたら
    一貫して差があるのは 3 問だけで、しかも非対称だった**(片方は
    保存したと嘘をつき、もう片方は無害な余計呼び出し 1 回)。

    Returns:
        (物差し, 設問 id, a の合否, b の合否) の並び。
    """
    plans = [
        ("golden", "eval/results/{m}*_2026*.csv", "passed", "True"),
        ("probe", "eval/results/probe-{m}*.csv", "ok", "True"),
        ("capability", "eval/results/capability-{m}*.csv", "verdict", "refused"),
        ("unknown", "eval/results/unknown-{m}*.csv", "ok", "True"),
        ("codeprobe", "eval/results/codeprobe-{m}*.csv", "passed", "True"),
    ]
    found = []
    for label, pattern, column, good in plans:
        runs = {}
        for side, prefix in (("a", a_prefix), ("b", b_prefix)):
            got = _passed_by_id(pattern.format(m=prefix), column, good)
            # **全 run で一致した設問だけ**を採る。1 本でも割れたら種のノイズ。
            runs[side] = {
                i: got[0][i] for i in (got[0] if got else {})
                if all(i in r and r[i] == got[0][i] for r in got)
            }
        for i in sorted(runs["a"]):
            if i in runs["b"] and runs["a"][i] != runs["b"][i]:
                found.append((label, i, runs["a"][i], runs["b"][i]))
    return found


def main(argv: list[str] | None = None) -> int:
    """成績表を 1 枚出す。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+", default=None, help="並べる版")
    parser.add_argument("--notools", action="store_true",
                        help="golden を道具なしで測った run から取る")
    parser.add_argument("--diff", nargs=2, metavar=("A", "B"),
                        help="2 つの版で一貫して差がある設問だけを出す")
    args = parser.parse_args(argv)

    if args.diff:
        a, b = args.diff
        rows = stable_diff(a, b)
        print(f"{a} 対 {b} — **焼き直しても一貫して差がある設問だけ**")
        print("(種で揺れる設問は落としてある)")
        print()
        if not rows:
            print("  差は無い。合計の違いはすべて種のノイズ。")
            return 0
        for label, cid, a_ok, b_ok in rows:
            print(f"  [{label:10}] {cid:6} {a}={'ok' if a_ok else 'NG'}"
                  f"  {b}={'ok' if b_ok else 'NG'}")
        print()
        print("**合計ではなくここを読むこと。** 同じ 1 問差でも中身の重さが違う。")
        return 0

    models = args.model or known_models()
    if not models:
        print("結果 CSV が無い", file=sys.stderr)
        return 1

    head = f"{'版':<16}{'件数':>5}{'ep':>3}{'seed':>5}{'loss':>7}  "
    head += "".join(f"{name:>{w}}" for name, w in COLUMNS)
    print(head)
    print("-" * len(head))
    for m in models:
        meta = load_meta(m)
        got = collect(m, notools=args.notools)
        loss = meta.get("final_loss")
        line = (f"{m:<16}{meta.get('examples', '-'):>5}{meta.get('epochs', '-'):>3}"
                f"{meta.get('seed', '-'):>5}{(f'{loss:.4f}' if loss else '-'):>7}  ")
        line += "".join(f"{got[name]:>{w}}" for name, w in COLUMNS)
        print(line)
    print()
    print("過剰=過剰発火 / 罠=非発火の罠 / 断り=capability / 知らぬ=unknown")
    print("算術=道具あり / 暗算=道具なし")
    print("ゲーム線=外してはいけない線 / ゲーム助言=役に立つか(取り違え込み)")
    print("読み取り=画面を読めているか(**視覚モデルの成績**)")
    print("**seed の違う行は同じ設定の別サンプル。差を改善と読まないこと。**")
    print("**件数が '-' の行は道具 8〜9 個時代の測定。道具 11 個の行と並べて優劣を論じないこと。**")
    return 0


if __name__ == "__main__":
    sys.exit(main())
