"""音声で使い始めるまでの支度を 1 コマンドにする。

なぜ要るのか
------------
**この層が唯一のボトルネックになっている。** 2026-09-04 時点で実使用の記録は
`logs/journal.jsonl` に 0 件で、README が「機械生成の学習データは 6 回とも
手書きを超えられなかった。原因は発話を想像して作っていたこと」と書いている以上、
次の学習データも評価データも実使用からしか出てこない。

そこに入るまでに要る手順が 5 つある。

    cd してから venv を有効化
    PYTHONIOENCODING=utf-8 を設定(無いと日本語が化ける)
    VOICEVOX エンジンを別途起動(winget 版はパスが深く覚えられない)
    wakeword の閾値を較正
    モデル名を指定して cli を起動

**`jarvis/cli.py` は VOICEVOX が無いと黙って音声なしに落ちる。**
気づかないまま「声が返らない」状態で使うことになる。

何をするか
----------
支度だけして、結果を並べてから `jarvis.cli` に渡す。**隠さない。**
できなかったことは理由を添えて表示し、それでも進めるかどうかは呼び出し側が決める。

    python -m jarvis.start                # 支度して音声モードで対話に入る
    python -m jarvis.start --calibrate    # 支度して wake word の較正に入る
    python -m jarvis.start --check        # 支度と確認だけして終わる

**自動で直せないもの**(マイクが無い、モデルが焼かれていない)は直さない。
黙って代替に落ちるより、止めて理由を言うほうがよい。
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time
from typing import Final

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import tts  # noqa: E402

__all__ = ["find_voicevox", "ensure_ollama", "ensure_voicevox", "check_mic"]

#: VOICEVOX エンジンの実体を探す場所。winget は portable 展開なのでパスが深い。
VOICEVOX_HINTS: Final[tuple[str, ...]] = (
    r"{local}\Microsoft\WinGet\Packages\HiroshibaKazuyuki.VOICEVOX.CPU_*\VOICEVOX\vv-engine\run.exe",
    r"{local}\Microsoft\WinGet\Packages\HiroshibaKazuyuki.VOICEVOX_*\VOICEVOX\vv-engine\run.exe",
    r"{local}\Programs\VOICEVOX\vv-engine\run.exe",
    r"C:\Program Files\VOICEVOX\vv-engine\run.exe",
)

#: Ollama の環境変数。**サーバー起動時にしか効かない**ので、
#: ここで起こすときだけ渡せる。既に動いているサーバーには反映されない。
OLLAMA_ENV: Final[dict[str, str]] = {
    "OLLAMA_KEEP_ALIVE": "-1",
    "OLLAMA_NUM_PARALLEL": "1",
}


def find_voicevox() -> pathlib.Path | None:
    """VOICEVOX エンジンの実行ファイルを探す。無ければ None。"""
    local = os.environ.get("LOCALAPPDATA", "")
    for hint in VOICEVOX_HINTS:
        pattern = hint.format(local=local)
        head, _, tail = pattern.partition("*")
        if not tail:
            path = pathlib.Path(pattern)
            if path.is_file():
                return path
            continue
        parent = pathlib.Path(head).parent
        if not parent.is_dir():
            continue
        for hit in sorted(parent.glob(pathlib.Path(head).name + "*" + tail)):
            if hit.is_file():
                return hit
    return None


def ensure_ollama(*, wait: float = 20.0) -> tuple[bool, str]:
    """Ollama が応答するか確かめ、していなければ起こす。"""
    import httpx

    def alive() -> bool:
        try:
            httpx.get("http://127.0.0.1:11434/api/version", timeout=3.0)
        except httpx.HTTPError:
            return False
        return True

    if alive():
        return True, "既に動いている"
    exe = pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    if not exe.is_file():
        return False, f"見つからない: {exe}"
    subprocess.Popen([str(exe), "serve"], env={**os.environ, **OLLAMA_ENV},
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + wait
    while time.time() < deadline:
        time.sleep(1.0)
        if alive():
            return True, "起こした"
    return False, f"{wait:.0f} 秒待っても応答しない"


def ensure_voicevox(*, wait: float = 30.0) -> tuple[bool, str]:
    """VOICEVOX エンジンが応答するか確かめ、していなければ起こす。"""
    if tts.is_engine_running():
        return True, "既に動いている"
    exe = find_voicevox()
    if exe is None:
        return False, "見つからない(winget install HiroshibaKazuyuki.VOICEVOX.CPU)"
    subprocess.Popen([str(exe)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + wait
    while time.time() < deadline:
        time.sleep(1.5)
        if tts.is_engine_running():
            return True, f"起こした ({exe.parent.parent.name})"
    return False, f"{wait:.0f} 秒待っても応答しない"


def ensure_wakeword_models() -> tuple[bool, str]:
    """wake word の学習済みモデルがあるか見て、無ければ取ってくる。

    **openWakeWord はモデルを同梱しない。** `pip install` しただけでは
    `resources/models/` が空で、呼びかけたときに ONNX の `NO_SUCHFILE` で
    落ちる。パッケージは入っているので原因を疑う場所が分かりにくい。

    2026-09-08 にこの開発機で踏んだ。`docs/a1-voice-input.md` は
    「openWakeWord の学習済みモデルにそのまま含まれており」と書いており、
    **文書と実態が食い違っていた。**
    """
    from jarvis import wakeword

    if wakeword.models_are_installed():
        return True, "あり"
    message = wakeword.install_models()
    return wakeword.models_are_installed(), message


def check_mic() -> tuple[bool, str]:
    """入力デバイスがあるか見る。**無ければ止める。**

    wake word も push-to-talk もマイクが要る。無いまま進めると
    「呼んでも反応しない」という分かりにくい失敗になる。
    """
    try:
        import sounddevice as sd
    except ImportError:
        return False, "sounddevice が入っていない"
    try:
        inputs = [d for d in sd.query_devices() if d["max_input_channels"] > 0]
    except Exception as exc:  # noqa: BLE001 — ドライバ側の事情は色々ある
        return False, f"デバイスを列挙できない: {exc}"
    if not inputs:
        return False, "入力デバイスが無い"
    return True, f"{len(inputs)} 個(既定: {inputs[0]['name'][:34]})"


def check_model(name: str) -> tuple[bool, str]:
    """指定の版が Ollama に入っているか見る。"""
    from jarvis import client as llm

    try:
        listed = llm.get_client().list()
    except Exception as exc:  # noqa: BLE001
        return False, f"一覧を取れない: {exc}"
    models = getattr(listed, "models", None) or listed.get("models", [])
    names = {getattr(m, "model", None) or m.get("model") for m in models}
    if any(n == name or n == f"{name}:latest" for n in names if n):
        return True, "ある"
    return False, "焼かれていない(README の「自作モデルを自分の環境に用意する手順」)"


def main(argv: list[str] | None = None) -> int:
    """支度して、対話または較正に入る。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="jarvis-v18", help="使う版")
    parser.add_argument("--calibrate", action="store_true",
                        help="対話ではなく wake word の較正に入る")
    parser.add_argument("--check", action="store_true", help="支度と確認だけして終わる")
    parser.add_argument("--listen", action="store_true",
                        help="ハンズフリーではなく push-to-talk で入る")
    parser.add_argument("--no-voice", action="store_true", help="音声合成を使わない")
    args, rest = parser.parse_known_args(argv)

    # **これは子プロセスのため。** 毎回手で設定させない。
    # **この print 自身には効かない。**(2026-10-31 に実測して直した注記)
    # `sys.stdout` は起動時に作られているので、後から環境変数を置いても
    # この層の出力の文字コードは変わらない。ここで効くのは、このあと起こす
    # 子（cli / VOICEVOX / ollama）だけ。
    # **自分の出力を UTF-8 に強制はしない。** cp932 のコンソールでは
    # かえって化けるため（UTF-8 を前提に読む相手へ出力を渡す場合とは逆の事情）。
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    print("支度をします。")
    steps: list[tuple[str, bool, str]] = []
    ok, why = ensure_ollama()
    steps.append(("Ollama", ok, why))
    if ok:
        steps.append((f"版 {args.model}", *check_model(args.model)))
    if not args.no_voice:
        steps.append(("VOICEVOX", *ensure_voicevox()))
    steps.append(("マイク", *check_mic()))
    # **呼びかけを使うときだけ確かめる。** テキストだけで使う人に
    # モデルの取得を強いる理由がない。
    # 呼びかけは既定(`--listen` を付けたときだけ push-to-talk になる)。
    if args.calibrate or not args.listen:
        steps.append(("wake word モデル", *ensure_wakeword_models()))

    width = max(len(name) for name, _, _ in steps)
    for name, good, why in steps:
        print(f"  {'OK ' if good else 'NG '} {name:<{width}}  {why}")

    fatal = [name for name, good, _ in steps if not good and name != "VOICEVOX"]
    if fatal:
        print()
        print(f"**{' / '.join(fatal)} が用意できていないので進めません。**")
        return 1
    if any(name == "VOICEVOX" and not good for name, good, _ in steps):
        print()
        print("VOICEVOX が無いので**声は返りません**(文字だけになります)。")

    if args.check:
        return 0

    print()
    if args.calibrate:
        print("wake word の較正に入ります。")
        print("**「呼びかけあり」と「なし」を両方測ります。** 片方だけでは決まりません。")
        print("距離(1m / 3m)や騒音(TV あり / なし)を変えて何度か回すこと。")
        from jarvis import wakeword
        return wakeword.main(["--calibrate", *rest])

    from jarvis import cli
    mode = ["--listen"] if args.listen else ["--wake"]
    if args.no_voice:
        mode.append("--no-voice")
    print(f"対話に入ります(--model {args.model} {' '.join(mode)})。")
    print("**うまくいかなかったら、その場で `/bad 理由` と打つこと。**")
    print("それが次の学習データになります。/journal で溜まり具合が見られます。")
    print()
    return cli.main(["--model", args.model, *mode, *rest])


if __name__ == "__main__":
    sys.exit(main())
