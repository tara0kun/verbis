"""LoRA を 16bit にマージし、Ollama が読める形に整えて登録する。

GGUF を自前で作らない理由
-------------------------
以前は Unsloth の `save_pretrained_gguf` で GGUF を作る道(`export_gguf.py`。
公開版では省いた)を使っていた。これは llama.cpp を取得してビルドする必要があり、
この環境では失敗した。

**そちらは要らない。** `ollama create` は safetensors ディレクトリを渡せば
GGUF への変換を内部で行う。llama.cpp も cmake も MSVC も不要である。
当初「ビルド環境が無いから GGUF は作れない」と結論していたが、これは誤りだった。

Ollama に載らなかった本当の理由
-------------------------------
`ollama create` は通るのに推論時に落ちていた。

    clip_init: failed to load model:
      load_hparams: image_mean/image_std arrays must have at least 3 elements, got 0 and 0
    mtmd_init_from_file: error: Failed to load CLIP model

当初これを「base に vision の重みが無いからだ」と推測したが、**外れていた**。
base には `model.visual.*` が 297 個ある。落ちていたのは
`clip.vision.image_mean` / `image_std` が空だったからで、この 2 つは
`preprocessor_config.json` からしか来ない。
Unsloth のマージ出力にはこのファイルが含まれていなかった。

だからこのスクリプトの仕事は 2 つしかない。

1. アダプタを 16bit にマージして safetensors で書き出す
2. **base のスナップショットから、マージ出力に欠けている補助ファイルを補う**

`config.json` は `Qwen3_5ForConditionalGeneration` のままにする。
テキスト専用(`Qwen3_5ForCausalLM`)への書き換えは
`Error: unsupported architecture` になる。Ollama の変換器が受けるのは
ConditionalGeneration の方であり、書き換えたのが敗因だった。

使い方:
    .venv-train\\Scripts\\python.exe train\\export_ollama.py --adapter train\\outputs\\jarvis-v2
    .venv-train\\Scripts\\python.exe train\\export_ollama.py --skip-merge --create
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Final

REPO = pathlib.Path(__file__).resolve().parent.parent

#: マージ出力に欠けやすく、Ollama の変換器が読む補助ファイル。
#: `preprocessor_config.json` だけが load-bearing(これが無いと CLIP が落ちる)。
#: 残りはトークナイザ周りで、揃えておかないと別の形で噛み合わなくなる。
AUX_FILES: Final[tuple[str, ...]] = (
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "merges.txt",
    "vocab.json",
)

#: 上のうち、無いと確実に推論が落ちるもの。欠けたまま先へ進ませない。
REQUIRED_AUX: Final[str] = "preprocessor_config.json"

MODELFILE_TEMPLATE: Final[str] = """\
# {name} — 自動生成 (train/export_ollama.py)
#
# RENDERER / PARSER に qwen3.5 を指定しているのは base の Modelfile が
# そうしているから。Ollama 0.32 系は chat template を Go テンプレートで
# 書かせず、モデル種別ごとの組み込みレンダラを使う。ここを自作テンプレートに
# 差し替えると tools と thinking の分岐が失われ、function calling が黙って死ぬ。
#
# SYSTEM をここに書いていないのは意図的。人格の骨格は jarvis/persona.py が
# 持ち、呼び出し側が毎回渡す。Modelfile に焼くと評価と対話で別の SYSTEM を
# 使う事故が起きる。

FROM {path}

TEMPLATE {{{{ .Prompt }}}}
RENDERER qwen3.5
PARSER qwen3.5

# base と同じ既定値。評価時は呼び出し側が temperature 0 を明示的に上書きする。
PARAMETER presence_penalty 1.5
PARAMETER temperature 1
PARAMETER top_k 20
PARAMETER top_p 0.95
"""


def find_base_snapshot(base: str) -> pathlib.Path:
    """HuggingFace のキャッシュから base のスナップショットを探す。"""
    slug = "models--" + base.replace("/", "--")
    root = pathlib.Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots"
    if not root.is_dir():
        raise FileNotFoundError(f"base のキャッシュが無い: {root}")
    snapshots = [p for p in root.iterdir() if p.is_dir()]
    if not snapshots:
        raise FileNotFoundError(f"スナップショットが空: {root}")
    # 複数あるときは補助ファイルが揃っているものを選ぶ。
    for snapshot in snapshots:
        if (snapshot / REQUIRED_AUX).is_file():
            return snapshot
    return snapshots[0]


#: 1 回の書き出しに要る空き容量の目安(GB)。
#:
#: 実測の内訳: merged が 8.8GB、`ollama create` が途中で書く F16 が 8.1GB、
#: fp16 が 5.0GB。q4 になるのは最後で、**そこまでは全部同時に存在する**。
#: 2026-08-25 に空き 14GB で `ollama create` が
#: 「There is not enough space on the disk」で落ちたので余裕を持たせてある。
REQUIRED_FREE_GB = 35


def check_disk(need_gb: int = REQUIRED_FREE_GB) -> bool:
    """空きが足りるか。足りなければ回収の手順を出して False。"""
    free_gb = shutil.disk_usage(REPO.anchor).free / 1024 ** 3
    print(f"C: の空き {free_gb:.1f} GB (目安 {need_gb} GB)")
    if free_gb >= need_gb:
        return True
    print("空きが足りない。**このまま走らせると変換の途中で落ちる。**",
          file=sys.stderr)
    print("  python train/reclaim.py         # 回収できる量を数える",
          file=sys.stderr)
    print("  python train/reclaim.py --yes   # 実際に回収する",
          file=sys.stderr)
    return False


def merge_16bit(adapter: pathlib.Path, out: pathlib.Path, max_seq: int) -> None:
    """アダプタを base に溶かして 16bit で書き出す。

    4bit のまま量子化してはいけない。必ず 16bit に戻してから
    Ollama に量子化させる(二重量子化は精度を落とす)。
    """
    from unsloth import FastLanguageModel

    started = time.perf_counter()
    model, processor = FastLanguageModel.from_pretrained(
        model_name=str(adapter),
        max_seq_length=max_seq,
        load_in_4bit=True,
        dtype=None,
    )
    print(f"読み込み {time.perf_counter() - started:.0f}s")

    started = time.perf_counter()
    model.save_pretrained_merged(str(out), processor, save_method="merged_16bit")
    print(f"マージ {time.perf_counter() - started:.0f}s")


def fill_aux_files(out: pathlib.Path, snapshot: pathlib.Path) -> list[str]:
    """マージ出力に欠けている補助ファイルを base から補う。"""
    copied = []
    for name in AUX_FILES:
        src, dst = snapshot / name, out / name
        if dst.is_file() or not src.is_file():
            continue
        shutil.copy2(src, dst)
        copied.append(name)
    return copied


def check_config(out: pathlib.Path) -> None:
    """architectures がテキスト専用に書き換わっていないか見る。

    `Qwen3_5ForCausalLM` は Ollama の変換器が受け付けない
    (`Error: unsupported architecture`)。過去にここを書き換えて詰まった。
    """
    path = out / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    arch = config.get("architectures") or []
    if "Qwen3_5ForConditionalGeneration" not in arch:
        raise SystemExit(
            f"config.json の architectures が {arch} になっている。\n"
            "Ollama の変換器が受けるのは Qwen3_5ForConditionalGeneration の方。\n"
            "テキスト専用への書き換えは元に戻すこと。"
        )


def ollama_create(name: str, out: pathlib.Path, modelfile: pathlib.Path, quant: str = "") -> int:
    # 絶対パスにするのは実測に基づく。相対パス(train/outputs/...)を書いたら
    # Ollama がレジストリのモデル名と解釈し、
    #   Error: pull model manifest: Get "https://train/v2/outputs/..."
    #          dial tcp: lookup train: no such host
    # で落ちた。ローカルのディレクトリだと分かる形で渡す必要がある。
    modelfile.write_text(
        MODELFILE_TEMPLATE.format(name=name, path=out.resolve().as_posix()),
        encoding="utf-8", newline="\n",
    )
    print(f"Modelfile: {modelfile}")
    print(f"ollama create {name} {('-q ' + quant) if quant else '(F16)'} ... 10〜15 分かかる")
    started = time.perf_counter()
    command = ["ollama", "create", name, "-f", str(modelfile)]
    if quant:
        # 量子化するのは実測に基づく。F16 は 9.3GB で 8GB の VRAM に載らず、
        # 44%/56% で CPU に溢れて「おはよう」1往復に 8.6 秒かかった。
        # 音声対話では成立しない。base の qwen3.5:4b と同じ q4_K_M に揃える。
        command += ["-q", quant]
    proc = subprocess.run(command, text=True, encoding="utf-8", errors="replace")
    print(f"\ncreate {time.perf_counter() - started:.0f}s / 終了コード {proc.returncode}")
    return proc.returncode


def smoke(name: str) -> int:
    """登録しただけで満足しない。実際に応答が返ることを確かめる。

    `ollama create` は CLIP の不整合があっても成功する。落ちるのは推論時。
    ここを飛ばすと「登録できた」で終わってしまう。

    HTTP API を使うのは実測に基づく。`ollama run <model> "<prompt>"` を
    `capture_output=True` で呼ぶと、応答を出したあと標準入力を待って戻らない
    (TTY が無いため)。1200 秒でタイムアウトし、**登録も推論も成功しているのに
    失敗に見えていた**。ハーネスは同じモデルで 70 問を完走していた。
    """
    ok = True
    for prompt in ("おはよう。", "3+4は?"):
        body = json.dumps({
            "model": name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_predict": 60},
            "keep_alive": "10m",
        }).encode()
        request = urllib.request.Request(
            "http://127.0.0.1:11434/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=1200) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - 原因を問わず失敗として報告する
            print(f"  {prompt!r:12} 失敗: {type(exc).__name__}: {exc}")
            ok = False
            continue

        text = ((payload.get("message") or {}).get("content") or "").strip()
        reason = payload.get("done_reason")
        print(f"  {prompt!r:12} {time.perf_counter() - started:5.1f}s "
              f"done_reason={reason} -> {text[:60]!r}")
        if not text:
            ok = False
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default=str(REPO / "train" / "outputs" / "jarvis-v2"))
    parser.add_argument("--out", default="", help="既定は <adapter>-merged")
    parser.add_argument("--base", default="unsloth/Qwen3.5-4B")
    parser.add_argument("--name", default="", help="Ollama のモデル名。既定はアダプタ名")
    parser.add_argument("--max-seq", type=int, default=2048)
    parser.add_argument("--skip-merge", action="store_true", help="マージ済みなら飛ばす")
    parser.add_argument("--keep-merged", action="store_true",
                        help="成功しても merged を消さない(既定は消す。8.8GB/版)")
    parser.add_argument("--skip-disk-check", action="store_true",
                        help="事前の空き容量検査を飛ばす")
    parser.add_argument("--create", action="store_true", help="ollama create まで走らせる")
    parser.add_argument(
        "--quant", default="",
        help="量子化方式(例 q4_K_M)。省略すると F16。8GB の VRAM には F16 は載らない",
    )
    args = parser.parse_args(argv)

    adapter = pathlib.Path(args.adapter)
    out = pathlib.Path(args.out) if args.out else adapter.parent / f"{adapter.name}-merged"
    name = args.name or adapter.name

    if not adapter.is_dir():
        print(f"アダプタが無い: {adapter}", file=sys.stderr)
        return 2

    print(f"アダプタ: {adapter}")
    print(f"出力先  : {out}")
    print(f"モデル名: {name}\n")

    # **走らせる前に見る。** 途中で落ちると 8.8GB の merged だけが残り、
    # 次の回でさらに積み上がる。それがディスクを食い潰した経緯だった。
    if not args.skip_disk_check and not check_disk():
        return 3

    if not args.skip_merge:
        out.mkdir(parents=True, exist_ok=True)
        merge_16bit(adapter, out, args.max_seq)
    elif not out.is_dir():
        print(f"--skip-merge を指定したが出力が無い: {out}", file=sys.stderr)
        return 2

    snapshot = find_base_snapshot(args.base)
    print(f"\nbase スナップショット: {snapshot}")
    copied = fill_aux_files(out, snapshot)
    print(f"補った補助ファイル: {copied or '(なし)'}")

    if not (out / REQUIRED_AUX).is_file():
        print(
            f"\n{REQUIRED_AUX} が無い。これが無いと clip loader が\n"
            "  image_mean/image_std arrays must have at least 3 elements\n"
            "で落ちる。base のスナップショットを確認すること。",
            file=sys.stderr,
        )
        return 1

    check_config(out)
    print("config.json の architectures を確認した")

    if not args.create:
        print("\n--create を付けると ollama create まで走る")
        return 0

    modelfile = REPO / "train" / f"Modelfile.{name}"
    code = ollama_create(name, out, modelfile, args.quant)
    if code != 0:
        return code

    print("\n=== 実際に応答するか確かめる ===")
    result = smoke(name)

    # **成功したら merged は用済み。** アダプタ(101MB)から 3 分で作り直せる。
    # 残すと 1 版あたり 8.8GB 積み上がる。--keep-merged で残せる。
    if result == 0 and not args.keep_merged and not args.skip_merge:
        used = sum(f.stat().st_size for f in out.rglob('*') if f.is_file())
        shutil.rmtree(out, ignore_errors=True)
        print(f"マージ済み {out.name} を片付けた ({used / 1024 ** 3:.1f} GB)。"
              "アダプタから作り直せる")

    # **Ollama の孤児 blob も自動で回収する。**
    #
    # merged の片付けだけでは足りなかった。v13/v14/v15 と 3 回焼いたあと、
    # merged は 0 件だったが **孤児 blob が 60.9GB 積もっていた**
    # (1 版あたり約 20GB)。reclaim.py は手で叩かないと動かない。
    #
    # 直近に書かれたものは reclaim 側で除外されるので、いま作ったモデルは消えない。
    if result == 0:
        try:
            sys.path.insert(0, str(REPO / "train"))
            from reclaim import orphan_blobs

            safe, _ = orphan_blobs()
            freed = 0
            for blob in safe:
                try:
                    size = blob.stat().st_size
                    blob.unlink()
                    freed += size
                except OSError:
                    pass  # 使用中のものは次回に回す
            if freed:
                print(f"Ollama の孤児 blob を回収した ({freed / 1024 ** 3:.1f} GB)")
        except Exception as error:  # noqa: BLE001 - 回収の失敗で焼き上がりを壊さない
            print(f"孤児 blob の回収に失敗(無害): {error}")
        print("Ollama 側の中間 blob は python train/reclaim.py で回収できる")
    return result


if __name__ == "__main__":
    sys.exit(main())
