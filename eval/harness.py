"""golden set を 1 問ずつ流し、結果 CSV とカテゴリ別ベースライン表を出す B0 の評価ランナー。

出力は 2 つ。
  eval/results/<model>_<YYYYmmdd-HHMMSS>.csv       … 1 行 1 問の生データ
  eval/results/<model>_<YYYYmmdd-HHMMSS>.meta.json … 環境フィンガープリントと推論パラメータ

meta.json を必ず書くのは、ハードとバックエンドが変われば temperature 0 でも出力が変わるため。
GPU / driver / ollama version / model digest / 実際に送った options が残っていないベースラインは、
学習後の数字と比較できず、記録として無価値になる。

使い方:
    python eval/harness.py --model qwen3.5:4b
    python eval/harness.py --model qwen3.5:4b --limit 5 --category tool

TODO(B2 以降): LLM-as-judge による質的評価はここには入れない。B0 は regex で機械判定できる
項目(文数・記号・語尾・tool 一致)だけを測り、judge はローカル Qwen 系に限定して後で足す。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import pathlib
import json
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

_EVAL_DIR = Path(__file__).resolve().parent
_ROOT = _EVAL_DIR.parent
# `python eval/harness.py` でも `pytest eval/` でも同じ import が通るようにする。
# sys.path[0] は前者では eval/、後者では pytest が決めるため、両方を明示的に載せる。
for _p in (str(_ROOT), str(_EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from test_style import check_expectations, check_style  # noqa: E402

from jarvis.client import chat, metrics  # noqa: E402
from jarvis.persona import PERSONA_VERSION, SYSTEM_PROMPT  # noqa: E402
from jarvis.tools import TOOL_IMPLS, TOOLS, reset_memory, set_live_search  # noqa: E402
from jarvis import memory  # noqa: E402

# 評価中は実際のウェブ検索をしない。実検索は日によって結果が変わるため、
# 有効にすると学習前後の比較が成立しなくなる。既定は False だが、
# 環境変数 JARVIS_LIVE_SEARCH が立っていても評価では必ず落とす。
set_live_search(False)

# 記憶も明示的に揮発させる。既定は `:memory:` なので今は不要だが、
# 既定が変わった瞬間に**評価を1回流すだけで本人の記憶が全部消える**。
# 取り返しがつかない事故なので、既定に頼らずここで固定する。
memory.set_db_path(":memory:")

DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_GOLDEN = _EVAL_DIR / "golden_set.jsonl"
DEFAULT_RESULTS_DIR = _EVAL_DIR / "results"
# jarvis.client.chat の既定値に合わせる。ここを下げると冗長な応答が途中で切れて
# 「文数超過」を見逃すので、違反を観測するために少し余裕を持たせている。
DEFAULT_NUM_PREDICT = 256
DEFAULT_TEMPERATURE = 0.0

# qwen3.5:4b はモデル同梱の PARAMETER が temperature 1 / top_p 0.95 / top_k 20 /
# presence_penalty 1.5 で、リクエストで上書きしない限り効き続ける。
# num_ctx も固定しないと出力が揺れる報告があるため、決定性に効くものは全部ピン留めする。
PINNED_OPTIONS: dict[str, Any] = {
    "top_k": 1,
    "top_p": 1.0,
    "min_p": 0.0,
    "seed": 0,
    "repeat_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "num_ctx": 4096,
}

CSV_FIELDS: tuple[str, ...] = (
    "timestamp",
    "model",
    "id",
    "category",
    "user",
    "response",
    "tool_called",
    "expected_tool",
    "tool_match",
    "sentences",
    "style_ok",
    "violations",
    "must_include_ok",
    "must_not_include_ok",
    "passed",
    "turns",
    "truncated",
    "thinking_len",
    "prefill_ms",
    "decode_ms",
    "total_ms",
    "wall_ms",
    "prompt_tokens",
    "completion_tokens",
    "tok_per_s",
    "temperature",
    "num_predict",
    "think",
    "tools_enabled",
    "tool_error",
    "error",
)


class GoldenSetError(ValueError):
    """golden_set.jsonl の読み込みに失敗したときに投げる。"""


def _field(obj: Any, key: str, default: Any = None) -> Any:
    """dict でも pydantic モデルでも同じように 1 階層読む。

    client.chat の戻り値の実体(素の dict か ollama.ChatResponse か)に harness を
    縛らないための最小アクセサ。

    Args:
        obj: dict か属性アクセスできるオブジェクト。
        key: 読みたいキー。
        default: 取れなかったときの値。

    Returns:
        値、または default。
    """
    if obj is None:
        return default
    value = obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)
    return default if value is None else value


def _plain(obj: Any) -> Any:
    """pydantic モデルを JSON 互換の dict に落とす。dict ならそのまま。"""
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        return dump(exclude_none=True)
    if isinstance(obj, Mapping):
        return dict(obj)
    return obj


def response_text(resp: Any) -> str:
    """レスポンスから本文を取り出す。

    Args:
        resp: client.chat の戻り値。

    Returns:
        前後の空白を落とした本文。
    """
    return str(_field(_field(resp, "message"), "content", "")).strip()


def thinking_text(resp: Any) -> str:
    """レスポンスから thinking を取り出す。

    think=False が効いていれば常に空になる。空でなければ思考トレースの生成時間が
    レイテンシに乗っているということなので、ベースラインの解釈が変わる。

    Args:
        resp: client.chat の戻り値。

    Returns:
        thinking 文字列。無ければ空文字列。
    """
    return str(_field(_field(resp, "message"), "thinking", "")).strip()


def extract_tool_calls(resp: Any) -> list[tuple[str, dict[str, Any]]]:
    """レスポンスから (関数名, 引数) を取り出す。

    Ollama の arguments は dict で返るので json.loads は不要。

    Args:
        resp: client.chat の戻り値。

    Returns:
        (関数名, 引数 dict) のリスト。tool_calls が無ければ空。
    """
    calls = _field(_field(resp, "message"), "tool_calls", []) or []
    out: list[tuple[str, dict[str, Any]]] = []
    for call in calls:
        fn = _field(call, "function")
        out.append((str(_field(fn, "name", "")), dict(_field(fn, "arguments", {}) or {})))
    return out


def assistant_message(resp: Any) -> dict[str, Any]:
    """tool round-trip 用に assistant メッセージを組み立てる。

    tool_calls は自前で再構築せず、返ってきた形をそのまま JSON 化して渡す
    (再構築するとモデル側が期待するフィールドを落とす恐れがある)。

    Args:
        resp: 1 ターン目の戻り値。

    Returns:
        messages に append できる dict。
    """
    message = _field(resp, "message")
    out: dict[str, Any] = {"role": "assistant", "content": _field(message, "content", "") or ""}
    calls = _field(message, "tool_calls")
    if calls:
        out["tool_calls"] = [_plain(c) for c in calls]
    return out


_JSON_TYPES: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def validate_tool_args(
    name: str,
    args: Mapping[str, Any],
    tools: Sequence[Mapping[str, Any]] = TOOLS,
) -> list[str]:
    """返ってきた arguments を TOOLS の schema と突き合わせる。

    Ollama の tool 引数は schema に厳密に従うとは限らない(公式サンプルにも
    キャストの注意書きがある)。STT 経由の崩れた入力ではここが実際に壊れるので、
    実行前に検出できるようにしておく。

    Args:
        name: モデルが呼んだ関数名。
        args: モデルが返した引数。
        tools: 突き合わせる tool 定義。既定は jarvis.tools.TOOLS。

    Returns:
        問題の説明文字列のリスト。妥当なら空。
    """
    schema = next((t for t in tools if _field(_field(t, "function"), "name") == name), None)
    if schema is None:
        return [f"未定義のツール: {name}"]

    params = _field(_field(schema, "function"), "parameters", {}) or {}
    properties = _field(params, "properties", {}) or {}
    required = list(_field(params, "required", []) or [])

    problems: list[str] = []
    problems.extend(f"必須引数の欠落: {key}" for key in required if key not in args)
    problems.extend(f"schema に無い引数: {key}" for key in args if key not in properties)

    for key, value in args.items():
        declared = _field(properties.get(key) if isinstance(properties, Mapping) else None, "type")
        expected = _JSON_TYPES.get(str(declared)) if declared else None
        if expected is None:
            continue
        # bool は int の派生なので integer/number より先に弾く。
        if declared != "boolean" and isinstance(value, bool):
            problems.append(f"型不一致: {key} は {declared} だが bool")
        elif not isinstance(value, expected):
            problems.append(f"型不一致: {key} は {declared} だが {type(value).__name__}")
    return problems


def load_golden(
    path: Path | str = DEFAULT_GOLDEN,
    *,
    limit: int | None = None,
    categories: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """golden_set.jsonl を読み、expect の既定値を埋めて返す。

    Args:
        path: jsonl のパス。
        limit: 先頭から何件使うか。None なら全件。
        categories: 残すカテゴリ。None なら全カテゴリ。

    Returns:
        正規化済みケースのリスト。

    Raises:
        GoldenSetError: ファイルが無い、JSON が壊れている、必須項目が欠けている場合。
    """
    path = Path(path)
    if not path.exists():
        raise GoldenSetError(f"golden set が見つからない: {path}")

    cases: list[dict[str, Any]] = []
    problems: list[str] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"L{lineno}: JSON が壊れている ({exc.msg})")
            continue
        if not isinstance(raw, dict) or "id" not in raw or "user" not in raw:
            problems.append(f"L{lineno}: id と user は必須")
            continue

        expect = raw.get("expect") or {}
        cases.append(
            {
                "id": str(raw["id"]),
                "category": str(raw.get("category", "")),
                "user": str(raw["user"]),
                "expect": {
                    "tool": expect.get("tool") or None,
                    "must_include": list(expect.get("must_include") or []),
                    "must_not_include": list(expect.get("must_not_include") or []),
                    "max_sentences": int(expect.get("max_sentences") or 3),
                },
                "notes": str(raw.get("notes", "")),
            }
        )

    if problems:
        raise GoldenSetError("\n".join(problems))

    duplicates = {c["id"] for c in cases if [x["id"] for x in cases].count(c["id"]) > 1}
    if duplicates:
        raise GoldenSetError(f"id が重複している: {sorted(duplicates)}")

    if categories:
        wanted = set(categories)
        cases = [c for c in cases if c["category"] in wanted]
    return cases[:limit] if limit else cases


def _call_chat(
    chat_fn: Callable[..., Any],
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    temperature: float,
    num_predict: int,
    think: bool,
) -> Any:
    """決定性オプションをピン留めして chat を呼ぶ。

    client 側にも同じ既定があるが、ここでも明示的に送る。ベースラインの meta.json に
    「harness が何を要求したか」を残せないと、client の既定が変わったときに
    過去の数値と比較できなくなるため。
    """
    return chat_fn(
        model=model,
        messages=messages,
        tools=tools,
        temperature=temperature,
        num_predict=num_predict,
        think=think,
        **PINNED_OPTIONS,
    )


def _run_tool(name: str, args: Mapping[str, Any]) -> tuple[str, str]:
    """TOOL_IMPLS を引数バリデーション付きで実行する。

    Returns:
        (tool の出力文字列, 問題の説明)。問題が無ければ後者は空文字列。
    """
    problems = validate_tool_args(name, args)
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return (f"unknown tool: {name}", f"未実装のツール: {name}")
    try:
        return (str(impl(**args)), "; ".join(problems))
    except Exception as exc:  # noqa: BLE001 - tool の失敗で run 全体を落とさない
        return (f"tool error: {exc}", "; ".join([*problems, f"実行例外: {exc!r}"]))


#: 道具を挟んだやり取りを何ターンまで回すか。
#:
#: **既定の 2 は過去の全計測と揃えるための値で、本番より厳しい。**
#: jarvis/cli.py は 3(dev モードは 8)で回している。
#: 実測: v11 は g021 で recall_fact -> web_search と 2 つ繋ぐため、
#: 2 ターンだと最終応答に届かず**空応答**になる。3 なら
#: 「検索で確認できませんでした。」と正しく答える。
#: つまり golden の一部の失敗は**ハーネスの上限の artifact** であって
#: モデルの欠陥ではない。既定を変えると過去の数値と比較できなくなるので
#: 据え置き、--rounds で本番条件も測れるようにしてある。
DEFAULT_ROUNDS = 2


def run_case(
    case: Mapping[str, Any],
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    num_predict: int = DEFAULT_NUM_PREDICT,
    think: bool = False,
    use_tools: bool = True,
    rounds: int = DEFAULT_ROUNDS,
    chat_fn: Callable[..., Any] = chat,
) -> dict[str, Any]:
    """golden set の 1 ケースを実行し、CSV 1 行分の dict を返す。

    tool_calls が返った場合は TOOL_IMPLS を実行して 2 ターン目まで回す。
    スタイル判定と記録するメトリクスは、tool 結果を受けた後の最終応答のもの。

    Args:
        case: load_golden が返した正規化済みケース。
        model: Ollama のモデルタグ。
        temperature: 評価は greedy 固定。
        num_predict: 生成長の上限。
        think: 音声用途では False。
        use_tools: TOOLS を渡すか。False にすると tool schema 抜きの prefill が測れる。
        chat_fn: 差し替え用。既定は jarvis.client.chat。

    Returns:
        CSV_FIELDS のキーを持つ dict。
    """
    # remember_fact の内容が次のケースの recall_fact に漏れると、ベースラインが
    # 実行順と --limit に依存してしまう。ケースごとに記憶を空にしてから始める。
    reset_memory()

    expect = case.get("expect") or {}
    expected_tool = expect.get("tool") or ""
    row: dict[str, Any] = dict.fromkeys(CSV_FIELDS, "")
    row.update(
        {
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "model": model,
            "id": case.get("id", ""),
            "category": case.get("category", ""),
            "user": case.get("user", ""),
            "expected_tool": expected_tool,
            "temperature": temperature,
            "num_predict": num_predict,
            "think": think,
            "tools_enabled": use_tools,
            "turns": 0,
            "tool_match": False,
            "style_ok": False,
            "must_include_ok": False,
            "must_not_include_ok": False,
            "passed": False,
        }
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": case["user"]},
    ]
    started = time.perf_counter()
    try:
        resp = _call_chat(
            chat_fn,
            model=model,
            messages=messages,
            tools=TOOLS if use_tools else None,
            temperature=temperature,
            num_predict=num_predict,
            think=think,
        )
        calls = extract_tool_calls(resp)
        row["turns"] = 1
        executed: list[str] = []
        problems: list[str] = []

        # **実行したラウンドの分だけ記録する。** rounds=2 のとき、この loop は
        # 1 周して turns=2 で抜けるので、従来の 2 ターン固定と完全に一致する。
        while calls and row["turns"] < rounds:
            messages.append(assistant_message(resp))
            for name, args in calls:
                executed.append(name)
                output, problem = _run_tool(name, args)
                if problem:
                    problems.append(f"{name}: {problem}")
                messages.append({"role": "tool", "tool_name": name, "content": output})
            resp = _call_chat(
                chat_fn,
                model=model,
                messages=messages,
                tools=TOOLS if use_tools else None,
                temperature=temperature,
                num_predict=num_predict,
                think=think,
            )
            row["turns"] += 1
            calls = extract_tool_calls(resp)

        row["tool_called"] = "|".join(executed)
        row["tool_error"] = " / ".join(problems)
    except Exception as exc:  # noqa: BLE001 - 1 件の失敗で run 全体を止めない
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["wall_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return row

    row["wall_ms"] = round((time.perf_counter() - started) * 1000, 1)
    text = response_text(resp)
    row["response"] = text
    row["thinking_len"] = len(thinking_text(resp))

    called = {name for name, _ in extract_tool_calls(resp)} | (
        {n for n in row["tool_called"].split("|") if n}
    )
    row["tool_match"] = (called == {expected_tool}) if expected_tool else not called

    style = check_style(text, max_sentences=int(expect.get("max_sentences") or 3))
    inc_ok, exc_ok, content_violations = check_expectations(
        text, expect.get("must_include") or [], expect.get("must_not_include") or []
    )
    row["sentences"] = style.sentences
    row["style_ok"] = style.ok
    row["must_include_ok"] = inc_ok
    row["must_not_include_ok"] = exc_ok
    row["violations"] = " / ".join([*style.violations, *content_violations])
    row["passed"] = bool(style.ok and inc_ok and exc_ok and row["tool_match"] and not row["error"])

    try:
        m = metrics(resp)
    except Exception as exc:  # noqa: BLE001 - メトリクスが取れなくても応答は記録する
        row["error"] = f"metrics 失敗: {type(exc).__name__}: {exc}"
        return row

    for key in (
        "prefill_ms",
        "decode_ms",
        "total_ms",
        "prompt_tokens",
        "completion_tokens",
        "tok_per_s",
    ):
        row[key] = m.get(key, "")
    completion = m.get("completion_tokens")
    row["truncated"] = bool(completion) and int(completion) >= num_predict
    return row


def _get_json(url: str, timeout: float = 5.0) -> Any:
    """GET して JSON を返す。落ちていたら None。"""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as res:  # noqa: S310 - localhost 固定
            return json.loads(res.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError, TimeoutError):
        return None


def collect_fingerprint(host: str, model: str) -> dict[str, Any]:
    """ベースラインを後から比較可能にするための環境スナップショット。

    取れなかった項目は None のまま残す(取れなかったことも記録の一部)。

    Args:
        host: Ollama のホスト。
        model: 対象のモデルタグ。

    Returns:
        version / モデル digest / 常駐状況 / GPU を含む dict。
    """
    fp: dict[str, Any] = {
        "host": host,
        "ollama_version": None,
        "model_entry": None,
        "loaded": None,
        "gpu": None,
        "python": sys.version.split()[0],
        "platform": sys.platform,
    }

    version = _get_json(f"{host}/api/version")
    if isinstance(version, dict):
        fp["ollama_version"] = version.get("version")

    tags = _get_json(f"{host}/api/tags")
    if isinstance(tags, dict):
        fp["model_entry"] = next(
            (m for m in tags.get("models", []) if model in (m.get("name"), m.get("model"))),
            None,
        )

    # size_vram が size より小さければ CPU に溢れている = レイテンシの前提が変わる。
    ps = _get_json(f"{host}/api/ps")
    if isinstance(ps, dict):
        fp["loaded"] = next(
            (m for m in ps.get("models", []) if m.get("name") == model or m.get("model") == model),
            None,
        )

    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(
                [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            fp["gpu"] = out.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
    return fp


def save_fingerprint(csv_path: Path, model: str,
                     host: str = DEFAULT_HOST, **extra: Any) -> Path:
    """CSV の隣に環境スナップショットを置く。

    **ゲームの物差しもこれを書くこと。** 2026-09-12 に、同じ prompt・
    同じ seed・完全な greedy で、前日と違う答えが出た。コードは 1 文字も
    変わっていない(`git diff` が空)。何が変わったのか**確かめる術が
    無かった**。この repo は最初からこの問題を知っていて、ここに
    指紋を書く仕組みを持っていたのに、後から足した物差しが使って
    いなかった。

    Args:
        csv_path: 結果 CSV。`.csv` を `.meta.json` に替えて書く。
        model: 対象のモデルタグ。
        host: Ollama のホスト。
        **extra: 物差し側の条件(場面数、検索の有無など)。

    Returns:
        書いた meta の場所。
    """
    meta: dict[str, Any] = {
        "at": dt.datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "fingerprint": collect_fingerprint(host, model),
    }
    meta.update(extra)
    path = csv_path.with_suffix(".meta.json")
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


def _median(rows: Sequence[Mapping[str, Any]], key: str) -> float | str:
    """該当列の中央値。値が無い行は無視し、全滅なら "-"。

    prompt_tokens や tok_per_s は prefix cache ヒット時に None で返るので、
    空文字列と None の両方を落とす必要がある。
    """
    values = [float(r[key]) for r in rows if r.get(key) not in ("", None)]
    return round(statistics.median(values), 1) if values else "-"


def _rate(hit: int, total: int) -> str:
    """`3/5 (60%)` 形式の達成率。"""
    return "-" if not total else f"{hit}/{total} ({hit / total * 100:3.0f}%)"


def summarize(rows: Sequence[Mapping[str, Any]]) -> str:
    """カテゴリ別の集計表を文字列で返す。これが学習前ベースライン表になる。

    Args:
        rows: run_case が返した行のリスト。

    Returns:
        標準出力にそのまま出せる表。
    """
    order: list[str] = []
    for row in rows:
        if row["category"] not in order:
            order.append(row["category"])

    header = (
        f"{'category':<14}{'n':>4}  {'tool一致':<14}{'style合格':<14}{'総合合格':<14}"
        f"{'文数':>5}{'prefill':>9}{'decode':>9}{'tok/s':>8}{'err':>5}"
    )
    lines = [header, "-" * 100]

    def _line(label: str, subset: Sequence[Mapping[str, Any]]) -> str:
        ok = [r for r in subset if not r["error"]]
        return (
            f"{label:<14}{len(subset):>4}  "
            f"{_rate(sum(1 for r in ok if r['tool_match']), len(ok)):<14}"
            f"{_rate(sum(1 for r in ok if r['style_ok']), len(ok)):<14}"
            f"{_rate(sum(1 for r in ok if r['passed']), len(ok)):<14}"
            f"{_median(ok, 'sentences'):>5}"
            f"{_median(ok, 'prefill_ms'):>9}"
            f"{_median(ok, 'decode_ms'):>9}"
            f"{_median(ok, 'tok_per_s'):>8}"
            f"{sum(1 for r in subset if r['error']):>5}"
        )

    for category in order:
        lines.append(_line(category or "(未分類)", [r for r in rows if r["category"] == category]))
    lines.append("-" * 100)
    lines.append(_line("ALL", rows))

    truncated = [r["id"] for r in rows if r["truncated"] is True]
    if truncated:
        lines.append(f"注意: num_predict に達して打ち切られた応答がある: {truncated}")
    thinking = [
        r["id"] for r in rows if isinstance(r["thinking_len"], int) and r["thinking_len"] > 0
    ]
    if thinking:
        lines.append(f"注意: think=False のはずが thinking が返っている: {thinking}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI エントリポイント。"""
    # Windows のコンソールは cp932 なので、モデルが絵文字を返しただけで
    # print が UnicodeEncodeError を投げ、run 全体が落ちる。表示は諦めて計測を続ける。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama のモデルタグ")
    parser.add_argument("--golden", default=str(DEFAULT_GOLDEN), help="golden set の jsonl")
    parser.add_argument("--limit", type=int, default=None, help="先頭 N 件だけ流す")
    parser.add_argument("--category", default=None, help="カテゴリを絞る(カンマ区切り)")
    parser.add_argument("--num-predict", type=int, default=DEFAULT_NUM_PREDICT, help="生成長の上限")
    parser.add_argument(
        "--temperature", type=float, default=DEFAULT_TEMPERATURE, help="評価は 0 固定が既定"
    )
    parser.add_argument("--think", action="store_true", help="thinking を有効にして比較する")
    parser.add_argument("--no-tools", action="store_true", help="tools を渡さずに流す")
    parser.add_argument(
        "--rounds", type=int, default=DEFAULT_ROUNDS,
        help=f"道具を挟んだやり取りの上限ターン数(既定 {DEFAULT_ROUNDS})。"
             "本番の CLI は 3。既定が 2 なのは過去の計測と揃えるため",
    )
    parser.add_argument("--no-warmup", action="store_true", help="ウォームアップを省く")
    parser.add_argument("--out-dir", default=str(DEFAULT_RESULTS_DIR), help="結果の出力先")
    parser.add_argument(
        "--host", default=DEFAULT_HOST, help="環境フィンガープリント取得先の Ollama"
    )
    args = parser.parse_args(argv)

    categories = [c.strip() for c in args.category.split(",")] if args.category else None
    try:
        cases = load_golden(args.golden, limit=args.limit, categories=categories)
    except GoldenSetError as exc:
        print(f"golden set の読み込みに失敗:\n{exc}", file=sys.stderr)
        return 2
    if not cases:
        print("対象ケースが 0 件", file=sys.stderr)
        return 2

    # サーバ起動後の初回だけ結果が揺れる報告と、コールドロードが数十秒かかる実測がある。
    # 1 件目のケースがその影響を丸かぶりしないよう、空打ちを 1 回入れてから計測に入る。
    if not args.no_warmup:
        try:
            _call_chat(
                chat,
                model=args.model,
                messages=[{"role": "user", "content": "ok"}],
                tools=None,
                temperature=args.temperature,
                num_predict=8,
                think=args.think,
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"ウォームアップに失敗した。Ollama とモデルを確認すること: {exc}",
                file=sys.stderr,
            )
            return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model.replace(':', '-').replace('/', '-')}_{dt.datetime.now():%Y%m%d-%H%M%S}"
    csv_path = out_dir / f"{stem}.csv"
    meta_path = out_dir / f"{stem}.meta.json"

    rows: list[dict[str, Any]] = []
    # Excel が UTF-8 と判別できるよう BOM 付きで書く(Windows で開くのが前提)。
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_FIELDS), extrasaction="ignore")
        writer.writeheader()
        for i, case in enumerate(cases, start=1):
            row = run_case(
                case,
                model=args.model,
                temperature=args.temperature,
                num_predict=args.num_predict,
                think=args.think,
                use_tools=not args.no_tools,
                rounds=args.rounds,
            )
            rows.append(row)
            writer.writerow(row)
            fh.flush()  # 途中で落ちてもそこまでの計測を失わない
            mark = "ok " if row["passed"] else ("ERR" if row["error"] else "NG ")
            print(
                f"[{i:>3}/{len(cases)}] {mark} {row['id']:<6} "
                f"{row['category']:<12} {row['response'][:48]}"
            )

    meta = {
        "run": {
            "started_at": rows[0]["timestamp"] if rows else None,
            "model": args.model,
            "golden_set": str(Path(args.golden).resolve()),
            "cases": len(rows),
            "csv": str(csv_path.resolve()),
        },
        "inference": {
            "temperature": args.temperature,
            "num_predict": args.num_predict,
            "think": args.think,
            "tools_enabled": not args.no_tools,
            "pinned_options": PINNED_OPTIONS,
            "persona_version": PERSONA_VERSION,
            "system_prompt": SYSTEM_PROMPT,
            "tool_names": [_field(_field(t, "function"), "name") for t in TOOLS],
            # golden の中身の指紋。path だけでは、あとから設問を足した run と
            # 足す前の run を見分けられない。判定条件を事後監査するために残す。
            "golden_sha256": hashlib.sha256(
                pathlib.Path(args.golden).read_bytes()
            ).hexdigest(),
        },
        "environment": collect_fingerprint(args.host, args.model),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print(f"学習前ベースライン  model={args.model}  temperature={args.temperature}  "
          f"num_predict={args.num_predict}  think={args.think}  tools={not args.no_tools}")
    print(summarize(rows))
    print()
    print(f"CSV : {csv_path}")
    print(f"META: {meta_path}")
    return 1 if all(r["error"] for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
