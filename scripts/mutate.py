"""変異で試験の効きを測る。**殺されても変異を残さない。**

なぜ道具を別に置くのか
----------------------
2026-10-21、使い捨ての変異スクリプトを途中で強制終了したところ、
`finally` の復元が走らず**変異がソースに残った。** そのまま次の作業を
続けてしまい、試験が落ちてから気づいた。しかも「残骸が無いか」の確認で
`if False:` のような**足された行**だけを探し、**消えた行**(ガードの削除)を
見落とした。足される変異より消える変異のほうが見つけにくい。

同じことを二度やらないために、道具側で押さえる:

1. **始める前に控えを取る**(`.mutate-backup/`)。殺されても控えは残る
2. **始める前に前回の残骸を直す。** 控えが残っていたら、それは前回が
   途中で死んだ証拠。黙って直さず、**報告してから**戻す
3. **1 件ごとに、戻ったことを中身で確かめる。** 戻せなければそこで止める
4. 終わったら控えを消す

これは「検査する道具が黙って死ぬと、検査されていないことに誰も気付けない」
と同じ話で、**道具自身にも当てはまる。**

使い方
------
変異の定義を JSON の配列で渡す。`old` は 1 回だけ置換される:

    [{"name": "境界を1ずらす", "file": "jarvis/tools.py",
      "old": "if not 1 <= minutes <= _MAX_TIMER_MINUTES:",
      "new": "if not 1 < minutes <= _MAX_TIMER_MINUTES:"}]

    python scripts/mutate.py --spec 変異.json --tests eval/test_tools.py

**終了コードで判定する。** 本文に failed が出るかで見ると、pytest の
大文字 FAILED と取り違える(以前これで 9/9 を取り逃した)。

時間切れは「逃げた」と分ける。**測れなかったものを捕捉できたことにしない。**
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

#: 控えの置き場。**ここに物が残っていたら前回が途中で死んでいる。**
BACKUP_DIR: pathlib.Path = pathlib.Path(".mutate-backup")

#: 控えと元のパスの対応表。畳んだ名前から元に戻すのは危ういので表で持つ。
MANIFEST: pathlib.Path = BACKUP_DIR / "manifest.json"

#: 試験を回す python。**自分を走らせている interpreter をそのまま使う。**
#: `.venv/Scripts/python.exe` と相対パスで書いたら Windows の
#: `CreateProcess` が WinError 2 で落ちた。どの venv で測ったかが
#: 呼び出し方で決まるので、こちらのほうが取り違えも起きない。
PYTHON: str = sys.executable


def read_manifest() -> dict[str, str]:
    if not MANIFEST.exists():
        return {}
    try:
        raw = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def write_manifest(table: dict[str, str]) -> None:
    BACKUP_DIR.mkdir(exist_ok=True)
    MANIFEST.write_text(json.dumps(table, ensure_ascii=False, indent=1),
                        encoding="utf-8")


def tidy() -> None:
    """控えが空になったら置き場も消す。**残っていること自体が信号。**"""
    if not BACKUP_DIR.exists():
        return
    if read_manifest():
        return
    MANIFEST.unlink(missing_ok=True)
    if not any(BACKUP_DIR.iterdir()):
        BACKUP_DIR.rmdir()


def repair() -> int:
    """前回の残骸を戻す。戻した件数を返す。

    **黙って直さない。** 残っていたこと自体が、前回の測定が途中で
    終わっていたという事実である。
    """
    table = read_manifest()
    done = 0
    for name, origin in list(table.items()):
        saved = BACKUP_DIR / name
        target = pathlib.Path(origin)
        if not saved.exists():
            print(f"控えが無い: {origin}", file=sys.stderr)
            del table[name]
            continue
        shutil.copyfile(saved, target)
        saved.unlink()
        del table[name]
        done += 1
        print(f"**前回の残骸を戻した**: {origin}", file=sys.stderr)
    write_manifest(table)
    tidy()
    return done


def save(target: pathlib.Path) -> pathlib.Path:
    """控えを取る。対応表にも書く。**先に表を書く**(殺されても辿れる)。"""
    BACKUP_DIR.mkdir(exist_ok=True)
    name = str(target).replace("\\", "__").replace("/", "__")
    saved = BACKUP_DIR / name
    shutil.copyfile(target, saved)
    table = read_manifest()
    table[name] = str(target)
    write_manifest(table)
    return saved


def restore(target: pathlib.Path, saved: pathlib.Path) -> bool:
    """控えから戻す。**中身を比べて戻ったかを返す。**"""
    shutil.copyfile(saved, target)
    return target.read_bytes() == saved.read_bytes()


def release(saved: pathlib.Path) -> None:
    """控えを捨てる。対応表からも消す。"""
    table = read_manifest()
    table.pop(saved.name, None)
    saved.unlink(missing_ok=True)
    write_manifest(table)
    tidy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True,
                        help="変異の定義(JSON の配列)")
    parser.add_argument("--tests", nargs="+", required=True,
                        help="回す試験")
    parser.add_argument("--timeout", type=float, default=900.0,
                        help="1 件あたりの上限(秒)")
    parser.add_argument("--repair-only", action="store_true",
                        help="残骸を戻すだけで測らない")
    args = parser.parse_args(argv)

    left = repair()
    if left:
        print(f"**前回の測定は途中で終わっていた**（{left} 件戻した）。",
              file=sys.stderr)
    if args.repair_only:
        print(f"戻した件数: {left}")
        return 0

    mutants = json.loads(pathlib.Path(args.spec).read_text(encoding="utf-8"))
    if not isinstance(mutants, list) or not mutants:
        print("変異が空", file=sys.stderr)
        return 1

    caught = 0
    skipped = 0
    for spec in mutants:
        target = pathlib.Path(spec["file"])
        name = spec["name"]
        text = target.read_text(encoding="utf-8")
        if spec["old"] not in text:
            print(f"  [置換できない] {name}")
            skipped += 1
            continue
        saved = save(target)
        code: int | None = None
        try:
            target.write_text(text.replace(spec["old"], spec["new"], 1),
                              encoding="utf-8")
            try:
                done = subprocess.run([PYTHON, "-m", "pytest", *args.tests,
                                       "-q"], capture_output=True,
                                      timeout=args.timeout)
                code = done.returncode
            except subprocess.TimeoutExpired:
                code = None
        finally:
            if not restore(target, saved):
                print(f"**戻せなかった: {target}**。控えは {saved} に"
                      f"残してある。ここで止める", file=sys.stderr)
                return 2
            release(saved)
        if code is None:
            # **時間切れは「逃げた」ではない。** 測れていないので分ける。
            print(f"  [時間切れ] {name}")
            skipped += 1
        elif code != 0:
            caught += 1
            print(f"  捕捉  {name}")
        else:
            print(f"  **逃げた**  {name}")

    total = len(mutants) - skipped
    print()
    print(f"{caught}/{total} 捕捉"
          + (f"（測れなかった {skipped} 件は除く）" if skipped else ""))
    return 0 if total and caught == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
