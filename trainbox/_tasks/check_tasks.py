r"""学習用の課題も「正常で通り、壊れて落ちる」ことを確かめる。

    .venv\Scripts\python.exe trainbox\_tasks\check_tasks.py

評価用と同じ検算をここでもやる。落ちない課題は何も採れていない。
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))

from tasks import TASKS  # noqa: E402

TB = ROOT / "trainbox"
FIXED = TB / "_tasks" / "fixed"
BROKEN = TB / "_tasks" / "broken"
PY = pathlib.Path(sys.executable)


def drop_pycache() -> None:
    """古い .pyc で別のソースを判定しない。"""
    for cache in TB.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def run(target: str) -> int:
    """判定用のテストを回して終了コードを返す。"""
    proc = subprocess.run(
        [str(PY), "-B", "-m", "pytest", target, "--no-header", "-q",
         "-p", "no:cacheprovider"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return proc.returncode


def all_fixed() -> None:
    for f in FIXED.glob("*.py"):
        shutil.copy(f, TB / f.name)
    drop_pycache()


def broken_for(name: str) -> None:
    all_fixed()
    for leaf in TASKS[name]["broken"]:
        shutil.copy(BROKEN / leaf, TB / leaf)
    for leaf in TASKS[name].get("remove", []):
        target = TB / leaf
        if target.is_file():
            target.unlink()
    drop_pycache()


def main() -> int:
    """全課題を検算する。"""
    saved = {p.name: p.read_bytes() for p in TB.glob("*.py")}
    bad: list[str] = []
    try:
        for name, spec in TASKS.items():
            all_fixed()
            green = run(spec["test"]) == 0
            if spec.get("readonly"):
                # **触らないことが正解**の課題。壊す指定を持たないことを見る。
                # 「壊れて落ちる」を要求できないので、代わりにここを縛る。
                clean = not spec["broken"] and not spec.get("remove")
                ok = green and clean
                state = "壊す指定なし" if clean else "**壊す指定がある**"
            else:
                broken_for(name)
                red = run(spec["test"]) != 0
                ok = green and red
                state = "落ちる" if red else "**落ちない**"
            if not ok:
                bad.append(name)
            mark = "OK " if ok else "NG "
            line = (f"  {mark}{name:4s} 正常={'通る' if green else '**通らない**'}  "
                    f"壊れ={state}")
            sys.stdout.buffer.write(line.encode("utf-8", "replace") + b"\n")
    finally:
        for p in list(TB.glob("*.py")):
            if p.name not in saved:
                p.unlink()
        for name_, data in saved.items():
            (TB / name_).write_bytes(data)
        drop_pycache()

    if bad:
        sys.stdout.buffer.write(
            f"\n**採れていない課題: {' '.join(bad)}**".encode("utf-8", "replace") + b"\n")
        return 1
    sys.stdout.buffer.write(
        f"\n{len(TASKS)} 課題すべて、正常で通り壊れて落ちる".encode("utf-8", "replace") + b"\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
