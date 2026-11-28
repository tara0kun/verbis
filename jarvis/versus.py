"""同じ発話を複数の版にぶつけて、道具の発火と応答を並べる。

なぜ要るのか
------------
**版どうしの差は、断り方と道具の発火に集中している。** 応答を 1 つ見ても分からない。

    「金曜の19時で4人、居酒屋おさえといて」
      v11 : 予約の代行はいたしかねます。
      v16 : set_timer(4分) -> 「4分で計ります。」   <- 頼んでいないタイマーが立つ

この違いは並べて初めて見える。2026-09-03 のセッションでは
`c011` の照合・`p712` の最小対・v18 対 v19 の比較をすべて手で書いた。
最小対 10 本で 3 つの仮説を検証し 2 つを反証できたので、**手順としては効く**。
毎回スクリプトを書き直すのが無駄なだけである。

`eval/harness.py` との違いは目的にある。ハーネスは**決まった問題を機械が採点する**。
こちらは**思いついた発話を人が見て裁定する**。README が記録しているとおり、
機械生成の学習データは 6 回とも手書き 65 件を超えられず、
原因は「発話をこちらで想像して作っていた」ことだった。**狙って試した実物**を溜める。

書き込み系の道具は実行しない
----------------------------
**比較のたびにタイマーが立ち、記憶が汚れては使い物にならない。**
`jarvis.tools` が既に `READ_ONLY_TOOLS` と `WRITE_TOOLS` を分けているので、
読み取り専用だけ実行し、書き込み系は「呼ぼうとした」として引数だけ見せる。

道具を呼んだあとの往復まで回すのは、README が記録している
「CLI の欠陥だった。道具のやり取りを履歴に残す」を踏まえてのこと。
1 往復目だけ見ると、道具を呼んだ版の応答が空になって比較にならない。
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any, Final

from jarvis import client as llm
from jarvis.persona import SYSTEM_PROMPT
from jarvis.tools import READ_ONLY_TOOLS, TOOLS, call_tool

__all__ = [
    "DEFAULT_VERDICT_PATH",
    "available_models",
    "ask_one",
    "compare",
    "record_verdict",
]

#: 裁定の保存先。`logs/` は .gitignore 済み(生活の生ログが混ざるため)。
DEFAULT_VERDICT_PATH: Final[pathlib.Path] = (
    pathlib.Path(__file__).resolve().parent.parent / "logs" / "versus.jsonl"
)

#: 1 発話あたりの上限。人が見て裁定する道具なので、長い応答は不要。
NUM_PREDICT: Final[int] = 256

#: 比較のたびにモデルを載せ替えると 8GB では溢れる。短めに常駐させる。
KEEP_ALIVE: Final[str] = "10m"


def available_models() -> list[str]:
    """Ollama に入っている版を返す。取れなければ空。"""
    try:
        listed = llm.get_client().list()
    except Exception:  # noqa: BLE001 — ダッシュボードは落とさない
        return []
    out = []
    for m in getattr(listed, "models", None) or listed.get("models", []):
        name = getattr(m, "model", None) or (m.get("model") if isinstance(m, dict) else None)
        if name:
            out.append(name)
    return sorted(out)


def ask_one(model: str, utterance: str, *, execute_read_only: bool = True) -> dict[str, Any]:
    """1 つの版に 1 発話をぶつける。

    Args:
        model: Ollama のモデルタグ。
        utterance: ユーザーの発話。
        execute_read_only: 読み取り専用の道具を実際に実行して往復まで回すか。
            `False` にすると道具名と引数だけ見て 1 往復目で止める。

    Returns:
        `model` / `tool` / `arguments` / `executed` / `tool_result` /
        `content` / `prefill_ms` / `decode_ms` / `wall_ms` / `error` を持つ辞書。
        例外は投げない。**1 つの版が落ちても他の版の結果は見たい。**
    """
    started = time.perf_counter()
    row: dict[str, Any] = {
        "model": model, "tool": "", "arguments": {}, "executed": False,
        "tool_result": "", "content": "", "prefill_ms": 0.0, "decode_ms": 0.0,
        "wall_ms": 0.0, "error": "",
    }
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": utterance},
    ]
    try:
        first = llm.chat(model, messages, tools=TOOLS,
                         num_predict=NUM_PREDICT, keep_alive=KEEP_ALIVE)
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["wall_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return row

    message = first.get("message") or {}
    m = llm.metrics(first)
    row["prefill_ms"] = m.get("prefill_ms", 0.0)
    row["decode_ms"] = m.get("decode_ms", 0.0)
    row["content"] = (message.get("content") or "").strip()

    calls = message.get("tool_calls") or []
    if not calls:
        row["wall_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return row

    function = (calls[0] or {}).get("function") or {}
    row["tool"] = function.get("name") or ""
    row["arguments"] = function.get("arguments") or {}

    # **書き込み系は実行しない。** 比較のたびに状態が変わっては使えない。
    if not execute_read_only or row["tool"] not in READ_ONLY_TOOLS:
        row["wall_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return row

    row["executed"] = True
    row["tool_result"] = call_tool(row["tool"], row["arguments"])
    messages.append(message)
    messages.append({"role": "tool", "tool_name": row["tool"], "content": row["tool_result"]})
    try:
        second = llm.chat(model, messages, tools=TOOLS,
                          num_predict=NUM_PREDICT, keep_alive=KEEP_ALIVE)
        row["content"] = ((second.get("message") or {}).get("content") or "").strip()
        row["decode_ms"] += llm.metrics(second).get("decode_ms", 0.0)
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["wall_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return row


def compare(utterance: str, models: list[str], *,
            execute_read_only: bool = True) -> list[dict[str, Any]]:
    """同じ発話を複数の版に順にぶつける。

    **並列にしない。** Ollama は要求を直列化するので、同時に投げても速くならず、
    待ち時間が `prompt_eval_duration` に計上されて数字が濁る
    (README の「計測中は他のプロセスから Ollama を叩かない」と同じ理由)。
    """
    return [ask_one(m, utterance, execute_read_only=execute_read_only) for m in models]


def record_verdict(utterance: str, results: list[dict[str, Any]], *,
                   verdict: str = "", note: str = "",
                   path: pathlib.Path | None = None) -> pathlib.Path:
    """裁定を追記する。**発話と全版の応答をそのまま残す。**

    要約して残すと、あとで学習データにするときに元の言い回しが失われる。
    `logs/` は追跡外なので、生の発話が git に載ることはない。
    """
    target = path or DEFAULT_VERDICT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "user": utterance,
        "verdict": verdict,
        "note": note,
        "results": [
            {k: r[k] for k in ("model", "tool", "arguments", "executed", "content", "error")}
            for r in results
        ],
    }
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return target


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="同じ発話を複数の版に並べてぶつける")
    parser.add_argument("utterance", nargs="?", help="ぶつける発話")
    parser.add_argument("--model", action="extend", nargs="+", default=None,
                        help="比べる版。複数指定できる")
    parser.add_argument("--list", action="store_true", help="入っている版を並べる")
    parser.add_argument("--no-exec", action="store_true",
                        help="読み取り専用の道具も実行しない(発火だけ見る)")
    args = parser.parse_args()

    if args.list or not args.utterance:
        for name in available_models():
            print(f"  {name}")
        return 0

    models = args.model or available_models()[:2]
    if not models:
        print("比べる版が無い", file=__import__("sys").stderr)
        return 1
    for row in compare(args.utterance, models, execute_read_only=not args.no_exec):
        tool = row["tool"] or "なし"
        mark = "" if row["executed"] or not row["tool"] else " (実行せず)"
        print(f"  {row['model']:22} {tool:22}{mark}")
        if row["arguments"]:
            print(f"    引数: {json.dumps(row['arguments'], ensure_ascii=False)}")
        print(f"    {row['content'] or row['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
