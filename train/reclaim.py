"""ディスクを食い潰す中間物を数えて、必要なら回収する。

なぜ要るか
----------
2026-08-25 に **C: の空きが 14GB を切って `ollama create` が落ちた。**
1 晩に 4 版焼いただけでそうなった。内訳:

    ~/.ollama/models/blobs    141 GB のうち **122 GB が孤児**(manifest 9個が
                              参照するのは 19 blob だけで、実在は 59 個だった)
    train/outputs/*-merged/   1 版あたり 8.8 GB。アダプタ(101MB)から再生成できる

`ollama create` は q4 を作る前に F16(8.1GB) と fp16(5.0GB) を書く。
最終的に q4 だけが manifest から参照されるが、**中間 blob は残る。**
同じ名前で作り直すと前の blob も参照を失って積み上がる。
Ollama に「参照されていない blob だけ消す」コマンドは無い。

**回収してよい理由**

- 孤児 blob はどの manifest からも参照されていない。定義上どのモデルも使わない
- `*-merged/` は `train/outputs/jarvis-vN/` のアダプタから 3 分で再生成できる。
  アダプタ(101MB)は残す

使い方:
    python train/reclaim.py           # 数えるだけ。何も消さない(既定)
    python train/reclaim.py --yes     # 実際に消す
    python train/reclaim.py --keep-merged --yes   # merged は残して blob だけ
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import time
from typing import Final

REPO: Final[pathlib.Path] = pathlib.Path(__file__).resolve().parent.parent
OLLAMA: Final[pathlib.Path] = pathlib.Path.home() / ".ollama" / "models"

#: 直近この分数に更新された blob は触らない。
#:
#: **`ollama create` が書いている最中のものを消すと変換が壊れる。**
#: 実際、掃除した回では 2 ファイルがプロセスに掴まれていて消せなかった。
#: 消せないだけなら無害だが、消せてしまう瞬間があると壊れる。
BUSY_MINUTES: Final[int] = 10

#: この空きを下回ったら警告する。`ollama create` は一時的に 13GB ほど使う。
LOW_DISK_GB: Final[int] = 30


def referenced_blobs() -> set[str]:
    """manifest から参照されている blob 名を集める。"""
    names: set[str] = set()
    manifests = OLLAMA / "manifests"
    if not manifests.is_dir():
        return names
    for path in manifests.rglob("*"):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        digest = (data.get("config") or {}).get("digest")
        if digest:
            names.add(digest.replace(":", "-"))
        for layer in data.get("layers") or []:
            if layer.get("digest"):
                names.add(layer["digest"].replace(":", "-"))
    return names


def orphan_blobs() -> tuple[list[pathlib.Path], list[pathlib.Path]]:
    """(消せる孤児, 書き込み中かもしれないので除外した孤児) を返す。"""
    blobs = OLLAMA / "blobs"
    if not blobs.is_dir():
        return [], []
    referenced = referenced_blobs()
    cutoff = time.time() - BUSY_MINUTES * 60
    safe, busy = [], []
    for path in blobs.iterdir():
        if not path.is_file() or path.name in referenced:
            continue
        (safe if path.stat().st_mtime < cutoff else busy).append(path)
    return safe, busy


def merged_dirs() -> list[tuple[pathlib.Path, bool]]:
    """(マージ済みディレクトリ, 再生成の元が残っているか) の一覧。"""
    out = REPO / "train" / "outputs"
    if not out.is_dir():
        return []
    found = []
    for path in sorted(out.iterdir()):
        if not path.is_dir() or not path.name.endswith(("-merged", "-gguf")):
            continue
        stem = path.name.rsplit("-", 1)[0]
        adapter = out / stem / "adapter_model.safetensors"
        found.append((path, adapter.is_file()))
    return found


def size_of(path: pathlib.Path) -> int:
    """ファイルでもディレクトリでも合計バイト数を返す。"""
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def gb(size: float) -> str:
    """人が読む単位に。"""
    return f"{size / 1024 ** 3:6.1f} GB"


def main(argv: list[str] | None = None) -> int:
    """数えて、指示があれば回収する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="実際に消す(既定は数えるだけ)")
    parser.add_argument("--keep-merged", action="store_true",
                        help="*-merged/ は残して Ollama の孤児 blob だけ回収する")
    args = parser.parse_args(argv)

    free_before = shutil.disk_usage(REPO.anchor).free
    print(f"C: の空き {gb(free_before)}\n")

    safe_blobs, busy_blobs = orphan_blobs()
    blob_bytes = sum(p.stat().st_size for p in safe_blobs)
    print(f"■ Ollama の孤児 blob   {gb(blob_bytes)}  ({len(safe_blobs)} files)")
    if busy_blobs:
        print(f"  うち直近{BUSY_MINUTES}分に更新された {len(busy_blobs)} 件は"
              f"書き込み中かもしれないので除外した")

    targets: list[pathlib.Path] = list(safe_blobs)
    merged_bytes = 0
    if not args.keep_merged:
        print("\n■ 再生成できるマージ済みディレクトリ")
        for path, has_adapter in merged_dirs():
            size = size_of(path)
            if has_adapter:
                targets.append(path)
                merged_bytes += size
                print(f"  {gb(size)}  {path.name}  (アダプタあり — 回収する)")
            else:
                print(f"  {gb(size)}  {path.name}  **アダプタが無いので残す**")

    total = blob_bytes + merged_bytes
    print(f"\n回収できる合計 {gb(total)}")

    if not args.yes:
        print("\n数えただけで何も消していない。実行するなら --yes を付ける。")
        return 0

    removed = failed = 0
    for path in targets:
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            removed += 1
        except OSError as error:
            failed += 1
            print(f"  消せなかった: {path.name[:24]} — {error.strerror}")

    free_after = shutil.disk_usage(REPO.anchor).free
    print(f"\n{removed} 件を回収した" + (f"({failed} 件は使用中で失敗)" if failed else ""))
    print(f"C: の空き {gb(free_before)} -> {gb(free_after)}  "
          f"(+{gb(free_after - free_before)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
