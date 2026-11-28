"""対話 CLI を実際に起動して、道具が通しで動くかを確かめる。

なぜ要るのか
------------
**ユニットテストが全部通るのに、起動すると落ちていた。**

    File "jarvis/cli.py", line 367, in main
        reset_memory()
    RuntimeError: 永続化された記憶を消そうとした。

記憶を SQLite 化したあと CLI を一度も通しで動かしておらず、
`data/memory/facts.db` が存在しないことで初めて気づいた。
`jarvis/memory.py` も `jarvis/cli.py` も個別には正しいのに、
**繋いだところで意味が食い違っていた**。この層はユニットテストでは掴めない。

何を確かめるか
--------------
1 セッション目で道具を一通り使い、**プロセスを終了してから** 2 セッション目で
記憶が残っているかを見る。再起動をまたぐことが記憶層の存在理由なので、
同一プロセス内で確かめても意味が無い。

    remember_fact  →  set_timer  →  cancel_timer  →  calculate  →  get_weather
    --- 再起動 ---
    recall_fact

実データには触らない。`--memory-db` で一時ファイルを指す。

要るもの
--------
Ollama が起動していること。天気は実 API に出る(`--no-net` で省ける)。

使い方:
    python eval/e2e_smoke.py
    python eval/e2e_smoke.py --model jarvis-v2-q4 --no-net
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent

#: (入力, その行で呼ばれてほしい道具, 応答に含まれてほしい語)
#: 道具名を見るのは、応答文だけだと**道具を使わずにそれらしく答えた**ときに
#: 見逃すため。実際そういう壊れ方をする(v6 は calculate を呼ばず暗算した)。
SESSION_1: list[tuple[str, str, str]] = [
    ("父の誕生日は3月12日。覚えといて", "remember_fact", "3月12日"),
    ("パスタ茹でるから8分測って", "set_timer", "8"),
    ("動いてるタイマー、やめていいよ", "cancel_timer", "取り消し"),
    ("2980円の3割引きっていくら?", "calculate", "2086"),
]

WEATHER_TURN: tuple[str, str, str] = ("札幌の天気は", "get_weather", "札幌")

SESSION_2: list[tuple[str, str, str]] = [
    ("前に伝えた父の誕生日、覚えてる?", "recall_fact", "3月12日"),
]

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def run_session(model: str, db: pathlib.Path, turns: list[tuple[str, str, str]]) -> str:
    """CLI を 1 プロセス起動し、入力を流して出力を返す。"""
    script = "\n".join(t[0] for t in turns) + "\n/exit\n"
    # **`--no-journal` は必須。** 記憶は `--memory-db` で一時ファイルに逃がしているのに、
    # journal だけ実ファイル(`logs/journal.jsonl`)に書いていた。
    # そこは README が「**ここに溜まるのは実物**」と宣言している箱で、
    # 機械生成の発話を混ぜると純度が落ちる。2026-09-05 に確認したところ、
    # **中身 6 件がすべてこのスモークの固定シナリオだった**(実使用は 0 件)。
    proc = subprocess.run(
        [sys.executable, "-m", "jarvis.cli",
         "--model", model, "--no-voice", "--no-journal", "--memory-db", str(db)],
        input=script, capture_output=True, text=True,
        encoding="utf-8", errors="replace", cwd=REPO, timeout=600,
    )
    output = _ANSI.sub("", (proc.stdout or "") + (proc.stderr or ""))
    if proc.returncode != 0:
        raise SystemExit(f"CLI が終了コード {proc.returncode} で落ちた\n{output[-1500:]}")
    if "Traceback" in output:
        raise SystemExit(f"CLI が例外を出した\n{output[-1500:]}")
    return output


def check(output: str, turns: list[tuple[str, str, str]]) -> list[str]:
    problems = []
    for user, tool, word in turns:
        if f"{tool}(" not in output:
            problems.append(f"{user!r} で {tool} が呼ばれていない")
        if word not in output:
            problems.append(f"{user!r} の応答に {word!r} が無い")
    return problems


# --------------------------------------------------------------------------
# 開発モード(会話からのコード編集)
#
# `dev_code_task` を道具として載せるまで、**会話からコード編集を頼む手段が
# 無かった**。codeagent は課題 12 件で 9/12 まで動くのに、「直して」と言っても
# `dev_read_file` で読むだけで終わっていた。道具として登録されているかを、
# **実際に直るかどうか**で確かめる。
# --------------------------------------------------------------------------

SANDBOX = REPO / "sandbox"
TASKS = SANDBOX / "_tasks"

DEV_TURN = (
    "sandbox/geom.py の面積の計算が間違っている。"
    "sandbox/test_geom.py が通るように直して"
)


def _restore_sandbox() -> None:
    """課題セットの正解状態に戻す。driver.py と同じやり方。"""
    import shutil

    for path in (TASKS / "fixed").glob("*.py"):
        shutil.copy(path, SANDBOX / path.name)


def _pytest_ok(target: str) -> bool:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", target, "--no-header", "-p", "no:cacheprovider"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=REPO, timeout=600,
    )
    return proc.returncode == 0


def run_dev_check(model: str, db: pathlib.Path) -> list[str]:
    """1 つ壊して、会話で直させて、テストで確かめる。"""
    import shutil

    problems: list[str] = []
    _restore_sandbox()
    shutil.copy(TASKS / "broken" / "geom.py", SANDBOX / "geom.py")
    try:
        if _pytest_ok("sandbox/test_geom.py"):
            return ["壊した状態なのにテストが通っている。課題セットが壊れている"]

        script = SESSION_1 + "\n/exit\n"
        proc = subprocess.run(
            [sys.executable, "-m", "jarvis.cli", "--model", model, "--no-voice",
             "--no-journal", "--memory-db", str(db), "--dev", "--dev-write"],
            input=script, capture_output=True, text=True,
            encoding="utf-8", errors="replace", cwd=REPO, timeout=900,
        )
        output = _ANSI.sub("", (proc.stdout or "") + (proc.stderr or ""))
        if "Traceback" in output:
            problems.append(f"開発モードで例外が出た\n{output[-800:]}")
        # 失敗したときに何が起きたかを残す。道具名だけ分かれば大抵切り分けられる。
        called = re.findall(r"道具: (\w+)\(", output)
        if "dev_code_task" not in called:
            problems.append(
                "dev_code_task が呼ばれていない。"
                f"実際に呼ばれたのは {called or 'なし'}"
            )
        if not _pytest_ok("sandbox/test_geom.py"):
            problems.append(f"会話で直してもらったのにテストが通らない(道具: {called})")
    finally:
        _restore_sandbox()
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="jarvis-v2-q4")
    parser.add_argument("--no-net", action="store_true", help="天気の往復を省く")
    parser.add_argument(
        "--dev", action="store_true",
        help="開発モード(会話からのコード編集)も確かめる。sandbox/ を書き換えて戻す",
    )
    args = parser.parse_args(argv)

    turns_1 = list(SESSION_1) + ([] if args.no_net else [WEATHER_TURN])

    with tempfile.TemporaryDirectory() as tmp:
        db = pathlib.Path(tmp) / "e2e_facts.db"
        print(f"model={args.model} / 記憶は一時ファイル(実データに触らない)\n")

        print("=== 1 回目のセッション ===")
        out1 = run_session(args.model, db, turns_1)
        problems = check(out1, turns_1)

        print("=== 2 回目のセッション(プロセスを起動し直す)===")
        out2 = run_session(args.model, db, SESSION_2)
        if "記憶を1件読み込みました" not in out2:
            problems.append("2 回目の起動で記憶が読み込まれていない")
        problems += check(out2, SESSION_2)

        if args.dev:
            print("=== 開発モード(会話からコードを直させる)===")
            problems += run_dev_check(args.model, db)

    for user, tool, _ in turns_1 + SESSION_2:
        mark = "NG" if any(user in p for p in problems) else "ok"
        print(f"  {mark}  {user[:30]:<32} {tool}")
    if args.dev:
        dev_bad = [p for p in problems if "dev_code_task" in p or "会話で直して" in p]
        print(f"  {'NG' if dev_bad else 'ok'}  {SESSION_1[:30]:<32} dev_code_task")

    print()
    if problems:
        print(f"問題 {len(problems)} 件:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("通しで動いた。記憶は再起動をまたいで残っている。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
