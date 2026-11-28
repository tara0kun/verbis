"""素のモデルに `trainbox/` の課題を解かせ、**成功した軌跡だけ**を集める。

なぜ要るか
----------
README にこう書いてある —「機械生成の学習データは 6 回とも手書きを
超えられなかった。**原因は発話を想像して作っていたこと**」。
`codetools` の v1〜v7 で同じことをした。**コードの軌跡を想像して書いた。**
その結果、置換の直後 20 回中 18 回が `run_tests` という癖が入り、
「1 ファイル 1 箇所直したらテストへ行く」モデルができた。

素の `qwen3.5:4b` は 17 課題で 14/17 通る(2026-09-08 実測)。
コード特化(12〜13)より上で、**学習が能力を削っている。**

そこで想像をやめる。**実際に通った軌跡だけを学習データにする。**
合否は pytest が決めるので、自己申告は使わない(拒否サンプリング)。

汚染
----
採取に使うのは `trainbox/`、評価に使うのは `sandbox/` で、
**ディレクトリが違う。** 目で確かめる必要がない。

使い方
------
    python train/harvest.py --samples 3
    python train/harvest.py --model qwen3.5:4b --temperature 0.7 --samples 4
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Final

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "trainbox" / "_tasks"))

TB = REPO / "trainbox"
FIXED = TB / "_tasks" / "fixed"
BROKEN = TB / "_tasks" / "broken"
PY = pathlib.Path(sys.executable)

from tasks import TASKS  # noqa: E402

#: 採取中に**作業してよい**場所。ここ以外は全部元へ戻す。
#:
#: 最初は `sandbox/` と `trainbox/_tasks/` だけを守っていたが足りなかった。
#: 2026-09-09 にエージェントが `jarvis/tools.py` を書き換え、recall_fact に
#: 類似度の**上限**を足して**記憶機能を壊した**(完全一致の問い合わせが
#: 上限を超えて除外される)。`files_changed` を見て軌跡は捨てていたが、
#: **ファイルを戻していなかった。**
WORKSPACE: Final[pathlib.Path] = REPO / "trainbox"

#: 控えから外す場所。生成物と外部の資産なので、戻す対象ではない。
GUARD_SKIP: Final[tuple[str, ...]] = (
    ".venv", ".venv-train", ".git", "__pycache__",
    "train/outputs", "train/data", "logs", "data",
    "unsloth_compiled_cache",
)


def snapshot() -> dict[str, bytes]:
    """trainbox 直下の .py をバイトで控える。"""
    return {p.name: p.read_bytes() for p in TB.glob("*.py")}


def _guarded_files() -> list[pathlib.Path]:
    """戻す対象。**`trainbox/` の直下以外の .py 全部。**"""
    out: list[pathlib.Path] = []
    for path in REPO.rglob("*.py"):
        rel = path.relative_to(REPO).as_posix()
        if any(rel.startswith(skip) or f"/{skip}/" in f"/{rel}" for skip in GUARD_SKIP):
            continue
        # trainbox 直下だけが作業場。_tasks の中は守る。
        if path.parent == WORKSPACE:
            continue
        out.append(path)
    return out


def guard_snapshot() -> dict[pathlib.Path, bytes]:
    """**作業場の外を全部控える。** 採取が壊しても残さないため。"""
    return {p: p.read_bytes() for p in _guarded_files()}


def guard_restore(saved: dict[pathlib.Path, bytes]) -> list[str]:
    """控えと違うものを戻し、**何が触られたか**を返す。

    作業場の外に**新しく作られた** .py も消す。置き去りにすると、
    次の採取でそれが検索に出てくる。
    """
    touched: list[str] = []
    for path, data in saved.items():
        if not path.is_file() or path.read_bytes() != data:
            touched.append(path.relative_to(REPO).as_posix())
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    for path in _guarded_files():
        if path not in saved:
            touched.append(path.relative_to(REPO).as_posix() + "(新規)")
            path.unlink()
    return touched


def restore(saved: dict[str, bytes]) -> None:
    """控えの状態へ戻す。課題中に作られたファイルは消す。"""
    for p in list(TB.glob("*.py")):
        if p.name not in saved:
            p.unlink()
    for name, data in saved.items():
        (TB / name).write_bytes(data)
    drop_pycache()


def drop_pycache() -> None:
    """**古い .pyc で別のソースを判定しない。**

    `shutil.copy` は mtime を今にするので、続けて回すと秒が揃い、
    同じサイズのファイルなら古いキャッシュが使われる
    (2026-09-08 に評価側で実際に踏んだ)。
    """
    for cache in TB.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def reset(task: str) -> None:
    """課題の初期状態を作る。"""
    for f in FIXED.glob("*.py"):
        shutil.copy(f, TB / f.name)
    for name in TASKS[task]["broken"]:
        shutil.copy(BROKEN / name, TB / name)
    # **作らせる課題**では、初期状態から消しておく。
    for name in TASKS[task].get("remove", []):
        target = TB / name
        if target.is_file():
            target.unlink()
    drop_pycache()


def judge(target: str) -> bool:
    """pytest で確かめる。**モデルの自己申告は使わない。**"""
    proc = subprocess.run(
        [str(PY), "-B", "-m", "pytest", target, "--no-header", "-q",
         "-p", "no:cacheprovider"],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=900,
    )
    return proc.returncode == 0


def main(argv: list[str] | None = None) -> int:
    """課題 x 頼み方 x 種で回し、通ったものだけ書き出す。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--samples", type=int, default=3,
                        help="温度つきで何本ずつ引くか(温度 0 の 1 本は別に必ず引く)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--out", default=str(REPO / "train" / "data" / "harvest_raw.jsonl"))
    parser.add_argument("--task", default=None, help="この課題だけ")
    args = parser.parse_args(argv)

    from jarvis import codeagent, devtools

    devtools.set_workspace(REPO)
    steps = args.steps if args.steps is not None else codeagent.MAX_STEPS

    names = [args.task] if args.task else list(TASKS)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    saved = snapshot()
    guarded = guard_snapshot()
    kept: list[dict] = []
    tried = 0
    started = time.time()
    try:
        for name in names:
            spec = TASKS[name]
            for ask_no, ask in enumerate(spec["asks"]):
                # 温度 0 の 1 本 + 温度つきの数本
                plans = [(0.0, None)] + [
                    (args.temperature, 1000 + s) for s in range(args.samples)
                ]
                for temp, seed in plans:
                    reset(name)
                    # **試験そのものを控える。** 書き換えて通した軌跡は採らない。
                    exam = REPO / spec["test"]
                    exam_before = exam.read_bytes()
                    backend = codeagent.LocalOllamaBackend(
                        args.model, temperature=temp, seed=seed)
                    began = time.time()
                    result = codeagent.run_code_task(
                        ask, backend=backend, max_steps=steps,
                        checkpoint=False, keep_messages=True,
                    )
                    ok = judge(spec["test"])
                    # 2026-09-10 の監査で、採れた 101 本中 2 本が
                    # 判定用のテストを書き換えて通していた。**手本にしない。**
                    if exam.read_bytes() != exam_before:
                        ok = False
                    # **評価セットを触っていないか。** 触っていたら戻して捨てる。
                    touched = guard_restore(guarded)
                    outside = [f for f in result.files_changed
                               if not f.replace(chr(92), "/").startswith("trainbox/")]
                    tried += 1
                    mark = "○" if ok and not touched and not outside else "×"
                    note = ""
                    if touched:
                        note = f"  **評価セットを触った: {' '.join(touched[:3])}**"
                    elif outside:
                        note = f"  **外を触った: {' '.join(outside[:3])}**"
                    line = (f"  {mark} {name:4s} ask{ask_no} "
                            f"温度{temp:.1f} 種{seed if seed else '-':>5} "
                            f"{result.turns:2d}周 {time.time() - began:5.1f}s{note}")
                    sys.stdout.buffer.write(line.encode("utf-8", "replace") + b"\n")
                    sys.stdout.flush()
                    if not ok or touched or outside:
                        continue
                    kept.append({
                        "task": name,
                        "ask_no": ask_no,
                        "ask": ask,
                        "model": args.model,
                        "temperature": temp,
                        "seed": seed,
                        "turns": result.turns,
                        "truncated": result.truncated,
                        "files_changed": result.files_changed,
                        "messages": result.messages,
                    })
    finally:
        restore(saved)
        left = guard_restore(guarded)
        if left:
            sys.stdout.buffer.write(
                f"**評価セットを戻した: {' '.join(left)}**".encode("utf-8", "replace") + b"\n")

    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in kept),
        encoding="utf-8",
    )
    summary = (
        f"\n{args.model}: {len(kept)} / {tried} 本が通った"
        f"  ({time.time() - started:.0f} 秒)\n{out_path}"
    )
    sys.stdout.buffer.write(summary.encode("utf-8", "replace") + b"\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
