"""実運用条件での prefill / decode 分離レイテンシベンチ(B0 の go/no-go 判定用)。

測るのは合成条件ではなく本番と同じ入力である:

  - 実際の ``jarvis.persona.SYSTEM_PROMPT`` を載せる
  - 実際の ``jarvis.tools.TOOLS`` を載せた場合と載せない場合を比較する
  - 短い発話と、STT が長文を吐いたときの長い発話を比較する
  - モデル未常駐(コールドロード)/ 常駐しているが prefix cache が外れた 1 回目 /
    定常状態(2 回目以降)を、混ぜずに別々に出す

音声対話の体感を決めるのは ``load + prefill``(最初のトークンが出るまで)なので、
そこを first-token として強調し、「wake → 応答開始 3 秒」の予算に対する内訳を出す。

なぜ 3 段階に分けるか: 同じ system + tools を毎ターン送る本番では prefix cache が
効いて prefill はほぼ一定になる。一方その cache が外れた回は入力全体を計算し直すので
桁が変わる。両方を 1 つの中央値に混ぜると、どちらの数字でもないものが出る。

注意: ``jarvis.client.chat`` は非ストリーミングなので、ここで出る first-token は
``load_duration + prompt_eval_duration`` による近似である。実 TTFT はこれに HTTP 往復と
1 トークンぶんの decode が乗る。「実測 TTFT」と名乗らせないためここに書いておく。

使い方:
    python bench/latency.py --model qwen3.5:4b --runs 5
    python bench/latency.py --skip-cold          # 常駐させたまま素早く回す
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import os
import pathlib
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

# `python bench/latency.py` をリポジトリルートから叩いたとき、sys.path に入るのは
# bench/ であってルートではない。パッケージを install しない運用を許すために足す。
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jarvis.client import chat, metrics  # noqa: E402
from jarvis.persona import SYSTEM_PROMPT  # noqa: E402
from jarvis.tools import TOOLS  # noqa: E402

try:  # client 側にアンロード実装があるならそれを使う(keep_alive=0 の送り方を一元化する)
    from jarvis.client import unload as _client_unload
except ImportError:  # pragma: no cover - 契約に含まれないので無くても動くようにする
    _client_unload = None

DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_RUNS = 5
DEFAULT_KEEP_ALIVE = "30m"

# 音声応答は 1〜3 文。生成長を固定しないと decode 時間が発話ごとにばらついて比較できない。
DEFAULT_NUM_PREDICT = 96

# wake ワード検出 → 最初の音が出るまでの体感許容。STT の確定待ち・TTS の初音・配線も
# ここから食うので、LLM が全部使ってよい予算ではない。
DEFAULT_BUDGET_MS = 3000.0

# 予算 3 秒のうち LLM の first-token に割り当ててよい比率。残りを STT 確定(数百 ms)と
# TTS 初音(数百 ms)に回す想定で 1/5 を緑、2/5 を黄の境界に置いた。
FIRST_TOKEN_GREEN_RATIO = 0.20
FIRST_TOKEN_YELLOW_RATIO = 0.40

# 日本語 1〜3 文は概ね 40〜120 トークン。TTS は 1 文目が出れば喋り始められるので、
# 「1 文目(約 40 トークン)が 1 秒で出るか」を緑、1.6 秒を黄の境界にした。
DECODE_GREEN_TPS = 40.0
DECODE_YELLOW_TPS = 25.0

# Ollama は %LOCALAPPDATA%\Programs\Ollama に入り、インストール直後のシェルでは
# PATH に載っていないことがある。フィンガープリント取得を諦めないための既定パス。
_OLLAMA_FALLBACK = (
    pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
)

# 同一プロンプトを繰り返すと prefix cache が効いて prefill が実態より速く出る。
# system + tools 部分の命中は本番でも起きるので歓迎だが、ユーザー発話まで同一にすると
# 計測が嘘になるため、条件ごとに別の発話を巡回させる。
SHORT_UTTERANCES: tuple[str, ...] = (
    "おはよう、今日の予定を教えてくれ",
    "今何時だ",
    "そろそろ出かける、傘は要るか",
    "十五分後にタイマーを頼む",
    "音楽を止めてくれ",
    "今日の東京の天気は",
)

LONG_UTTERANCES: tuple[str, ...] = (
    "ちょっと相談なんだけど、来週の火曜に友人と食事に行くことになっていて、"
    "その日は夕方まで大学の実験があって帰りが遅くなりそうなんだ、"
    "待ち合わせを七時にするか八時にするか迷っているんだけど、"
    "移動に一時間くらいかかることを考えるとどっちがいいと思う",
    "さっき部屋の掃除をしていたら去年買ったまま使っていない外付けのハードディスクが出てきて、"
    "容量は二テラバイトあるんだけど、写真のバックアップに使うか、"
    "作業用の一時領域にするか決めかねている、"
    "壊れたときの被害を考えるとどちらの使い方が無難だろうか",
    "今日は朝から頭が重くて集中できなくて、昼過ぎに少し寝たら余計にぼんやりしてしまって、"
    "夜までに片付けたい作業が二つ残っているんだけど、"
    "先に軽いほうを終わらせるのと、重いほうに手をつけるのと、"
    "どちらが結局早く終わると思う",
)


@dataclass(frozen=True)
class Condition:
    """計測条件 1 つぶん。"""

    key: str
    label: str
    with_tools: bool
    utterances: tuple[str, ...]


CONDITIONS: tuple[Condition, ...] = (
    Condition("no_tools_short", "tools なし / 短い発話", False, SHORT_UTTERANCES),
    Condition("tools_short", "tools あり / 短い発話", True, SHORT_UTTERANCES),
    Condition("no_tools_long", "tools なし / 長い発話", False, LONG_UTTERANCES),
    Condition("tools_long", "tools あり / 長い発話", True, LONG_UTTERANCES),
)

# 本番で最も多い形(ウェイクワード直後の短い指示、ツールは常時載っている)。
# 判定と 3 秒予算の内訳はこの条件を代表値として使う。
PRIMARY_CONDITION = "tools_short"

STATE_COLD = "cold"
STATE_FIRST = "warm_first"
STATE_STEADY = "warm"


@dataclass
class Sample:
    """1 リクエストぶんの実測値。CSV の 1 行に対応する。"""

    condition: str
    state: str
    run_index: int
    with_tools: bool
    utterance: str
    utterance_chars: int
    load_ms: float
    prefill_ms: float
    decode_ms: float
    total_ms: float
    wall_ms: float
    overhead_ms: float
    first_token_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    prefill_tok_per_s: float | None
    decode_tok_per_s: float | None
    done_reason: str
    tool_calls: str


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """dict でも属性アクセス型でも同じようにフィールドを取り出す。

    ``jarvis.client.chat`` は契約上 dict を返すが、ollama-python の ``ChatResponse``
    をそのまま返す実装もありうる。ベンチ側を壊さないため両対応にしておく。

    Args:
        obj: レスポンス本体、またはその一部。
        key: 取り出すキー名。
        default: 見つからないときの値。

    Returns:
        取り出した値。見つからなければ ``default``。
    """
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _ms(ns: Any) -> float:
    """Ollama の ns 単位フィールドを ms にする。欠損は 0.0 とみなす。"""
    if isinstance(ns, (int, float)):
        return float(ns) / 1_000_000.0
    return 0.0


def _num(value: Any) -> float:
    """数値でなければ 0.0 にして返す。"""
    return float(value) if isinstance(value, (int, float)) else 0.0


def _tool_call_names(resp: Any) -> list[str]:
    """レスポンスから呼ばれたツール名を取り出す。呼ばれていなければ空リスト。"""
    message = _get(resp, "message") or {}
    calls = _get(message, "tool_calls") or []
    names: list[str] = []
    for call in calls:
        function = _get(call, "function") or {}
        name = _get(function, "name")
        if name:
            names.append(str(name))
    return names


def _run_cmd(args: list[str]) -> str:
    """外部コマンドを叩いて出力を文字列で返す。取れなければ理由を文字列で返す。"""
    exe = shutil.which(args[0])
    if exe is None and args[0] == "ollama" and _OLLAMA_FALLBACK.exists():
        exe = str(_OLLAMA_FALLBACK)
    if exe is None:
        return f"(見つからない: {args[0]})"
    try:
        proc = subprocess.run(
            [exe, *args[1:]],
            capture_output=True,
            text=True,
            timeout=30,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"(失敗: {exc})"
    return (proc.stdout + proc.stderr).strip()


def fingerprint() -> dict[str, str]:
    """比較可能なベースラインにするための環境情報を集める。

    ハードとバックエンドが変わると同じ設定でも数値が変わる。環境情報のない
    ベンチ結果は後から比較できないので、CSV に必ず同梱する。

    Returns:
        表示・CSV 用の短い値と、サイドカーに落とす生出力を混ぜた辞書。
    """
    query = "--query-gpu=name,driver_version,memory.total,memory.used"
    gpu_lines = _run_cmd(["nvidia-smi", query, "--format=csv,noheader"]).splitlines()
    gpu = gpu_lines[0].strip() if gpu_lines and not gpu_lines[0].startswith("(") else "unknown"
    version = _run_cmd(["ollama", "--version"]).replace("ollama version is ", "").strip()
    return {
        "ollama_version": version,
        "gpu": gpu,
        "context_length_env": os.environ.get("OLLAMA_CONTEXT_LENGTH", "(未設定: サーバ既定 4096)"),
        "keep_alive_env": os.environ.get("OLLAMA_KEEP_ALIVE", "(未設定: 既定 5m)"),
        "num_parallel_env": os.environ.get("OLLAMA_NUM_PARALLEL", "(未設定)"),
        "raw_ollama_list": _run_cmd(["ollama", "list"]),
        "raw_ollama_ps": _run_cmd(["ollama", "ps"]),
        "raw_nvidia_smi": _run_cmd(["nvidia-smi", query, "--format=csv"]),
    }


def measure(
    model: str,
    utterance: str,
    *,
    with_tools: bool,
    num_predict: int,
    keep_alive: str,
    condition: str,
    state: str,
    run_index: int,
) -> Sample:
    """1 リクエストを投げて prefill / decode を分離した実測値を返す。

    ツールが呼ばれても 2 ターン目は投げない。ここで測りたいのは「発話 → 最初の応答が
    始まるまで」であって、tool round-trip の往復コストは別に扱うべき量だからである。

    Args:
        model: Ollama のモデルタグ。
        utterance: ユーザー発話。
        with_tools: ``jarvis.tools.TOOLS`` を載せるか。
        num_predict: 生成長の上限。条件間で揃える。
        keep_alive: モデル常駐時間。
        condition: 条件キー(CSV 用)。
        state: cold / warm_first / warm。
        run_index: 条件内の試行番号(1 始まり)。

    Returns:
        計測結果 1 件。
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": utterance},
    ]
    wall_start = time.perf_counter()
    resp = chat(
        model=model,
        messages=messages,
        tools=TOOLS if with_tools else None,
        temperature=0.0,
        num_predict=num_predict,
        think=False,
        keep_alive=keep_alive,
    )
    wall_ms = (time.perf_counter() - wall_start) * 1000.0

    met = metrics(resp)
    prefill_ms = _num(met.get("prefill_ms"))
    decode_ms = _num(met.get("decode_ms"))
    total_ms = _num(met.get("total_ms"))
    prompt_tokens = met.get("prompt_tokens")
    completion_tokens = met.get("completion_tokens")

    # metrics() の契約に load_duration は無いが、音声用途の体感を決めるのは
    # load + prefill なので生レスポンスから直接読む。
    load_ms = _ms(_get(resp, "load_duration"))

    decode_tps = met.get("tok_per_s")
    if not isinstance(decode_tps, (int, float)) and decode_ms > 0 and _num(completion_tokens) > 0:
        decode_tps = _num(completion_tokens) / (decode_ms / 1000.0)
    prefill_tps = None
    if prefill_ms > 0 and _num(prompt_tokens) > 0:
        prefill_tps = _num(prompt_tokens) / (prefill_ms / 1000.0)

    return Sample(
        condition=condition,
        state=state,
        run_index=run_index,
        with_tools=with_tools,
        utterance=utterance,
        utterance_chars=len(utterance),
        load_ms=load_ms,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        total_ms=total_ms,
        wall_ms=wall_ms,
        overhead_ms=total_ms - load_ms - prefill_ms - decode_ms,
        first_token_ms=load_ms + prefill_ms,
        prompt_tokens=int(prompt_tokens) if isinstance(prompt_tokens, (int, float)) else None,
        completion_tokens=(
            int(completion_tokens) if isinstance(completion_tokens, (int, float)) else None
        ),
        prefill_tok_per_s=float(prefill_tps) if isinstance(prefill_tps, (int, float)) else None,
        decode_tok_per_s=float(decode_tps) if isinstance(decode_tps, (int, float)) else None,
        done_reason=str(_get(resp, "done_reason") or ""),
        tool_calls="|".join(_tool_call_names(resp)),
    )


def unload(model: str) -> bool:
    """モデルを即アンロードしてコールドロードを測れる状態にする。

    Args:
        model: Ollama のモデルタグ。

    Returns:
        アンロード要求が例外なく通ったか。
    """
    try:
        if _client_unload is not None:
            _client_unload(model)
        else:
            chat(model=model, messages=[], keep_alive="0s")
    except Exception as exc:  # noqa: BLE001 - 落ちても残りの計測は続けたい
        print(f"  警告: アンロードに失敗した ({exc.__class__.__name__}: {exc})")
        return False
    return True


def _pick(samples: list[Sample], state: str) -> list[Sample]:
    """指定した state のサンプルだけ取り出す。"""
    return [s for s in samples if s.state == state]


def _median_of(samples: list[Sample], attr: str) -> float:
    """欠損を除いた中央値。全部欠損なら 0.0。"""
    values = [float(getattr(s, attr)) for s in samples if getattr(s, attr) is not None]
    return statistics.median(values) if values else 0.0


def _steady(by_condition: dict[str, list[Sample]], key: str) -> list[Sample]:
    """定常状態のサンプル。--runs 1 のときだけ 1 回目で代用する。"""
    samples = by_condition.get(key, [])
    steady = _pick(samples, STATE_STEADY)
    return steady or _pick(samples, STATE_FIRST)


def print_steady_table(by_condition: dict[str, list[Sample]]) -> None:
    """定常状態(2 回目以降)の集計表を出す。

    列幅を保つため条件は ASCII キーで並べる(日本語ラベルは凡例側に出す)。
    """
    header = (
        f"{'condition':<16}{'n':>3}  "
        f"{'first-token ms (med/min/max)':<28}"
        f"{'prefill':>9}{'in tok':>8}{'decode tok/s':>14}{'total ms':>10}"
    )
    print("[定常状態] モデル常駐 + prefix cache 命中(本番で最も多い状態)")
    print(header)
    print("-" * len(header))
    for cond in CONDITIONS:
        samples = _steady(by_condition, cond.key)
        if not samples:
            continue
        values = [s.first_token_ms for s in samples]
        span = f"{statistics.median(values):.0f} / {min(values):.0f} / {max(values):.0f}"
        print(
            f"{cond.key:<16}{len(samples):>3}  {span:<28}"
            f"{_median_of(samples, 'prefill_ms'):>9.0f}"
            f"{_median_of(samples, 'prompt_tokens'):>8.0f}"
            f"{_median_of(samples, 'decode_tok_per_s'):>14.1f}"
            f"{_median_of(samples, 'total_ms'):>10.0f}"
        )
    print()
    for cond in CONDITIONS:
        print(f"  {cond.key:<16} = {cond.label}")
    print()


def print_first_run_table(by_condition: dict[str, list[Sample]]) -> None:
    """各条件の 1 回目を別枠で出す。

    直前の条件とプロンプトの prefix が変わる回なので、prefix cache が効かない
    ぶんのコストがあればここに出る。定常比が 1.0x 前後なら影響は出ていない。
    先に混ぜて中央値を取ると、どちらの数字でもないものが出るので分けている。
    """
    print("[各条件の 1 回目] 直前と prefix が変わる回。定常比 1.0x なら cache ミスの影響なし")
    header = f"{'condition':<16}{'first-token ms':>15}{'prefill':>9}{'in tok':>8}{'定常比':>9}"
    print(header)
    print("-" * len(header))
    worst = 0.0
    for cond in CONDITIONS:
        first = _pick(by_condition.get(cond.key, []), STATE_FIRST)
        if not first:
            continue
        sample = first[0]
        steady_med = _median_of(_steady(by_condition, cond.key), "first_token_ms")
        ratio = sample.first_token_ms / steady_med if steady_med else float("nan")
        worst = max(worst, sample.first_token_ms)
        print(
            f"{cond.key:<16}{sample.first_token_ms:>15.0f}{sample.prefill_ms:>9.0f}"
            f"{(sample.prompt_tokens or 0):>8d}{ratio:>8.1f}x"
        )
    if worst > 1000.0:
        print(f"  注意: prefix cache が外れた回は first-token が最大 {worst:.0f} ms まで伸びた。")
        print(
            "  起動時と会話開始時に、本番と同じ system + tools で空打ちして"
            "prefix を温める設計にすること。"
        )
    print()


def print_tool_cost(by_condition: dict[str, list[Sample]]) -> None:
    """tool schema を載せることで増える入力量と prefill を出す。

    トークン数の増分は prompt_eval_count が総量を返すので定常状態でも正しく見える。
    prefill 時間の増分は cache の効き方で変わるため、条件切替直後(各条件の 1 回目)と
    定常状態の両方を並べて、どちらでいくら増えたかを見えるようにする。
    """
    with_tools = _steady(by_condition, "tools_short")
    without = _steady(by_condition, "no_tools_short")
    if not with_tools or not without:
        return
    tok_with = _median_of(with_tools, "prompt_tokens")
    tok_without = _median_of(without, "prompt_tokens")
    print(f"[tool schema のコスト] ツール {len(TOOLS)} 個・短い発話")
    print(
        f"  入力トークン : {tok_without:.0f} -> {tok_with:.0f} tok  (+{tok_with - tok_without:.0f})"
    )

    first_with = _pick(by_condition.get("tools_short", []), STATE_FIRST)
    first_without = _pick(by_condition.get("no_tools_short", []), STATE_FIRST)
    if first_with and first_without:
        delta = first_with[0].prefill_ms - first_without[0].prefill_ms
        print(
            f"  prefill(条件切替直後): {first_without[0].prefill_ms:.0f} -> "
            f"{first_with[0].prefill_ms:.0f} ms  ({delta:+.0f} ms)"
        )
    steady_delta = _median_of(with_tools, "prefill_ms") - _median_of(without, "prefill_ms")
    print(
        f"  prefill(定常状態)    : {_median_of(without, 'prefill_ms'):.0f} -> "
        f"{_median_of(with_tools, 'prefill_ms'):.0f} ms  ({steady_delta:+.0f} ms)"
    )
    print("  ツールを足すたびにこの表を取り直すこと。入力トークンはほぼ線形に伸びる。")
    print()


def print_cold(cold: Sample | None) -> None:
    """コールドロードを別枠で出す。ここは常駐運用の要否を決める数字である。"""
    if cold is None:
        print("[コールドロード] 未計測 (--skip-cold)")
        print()
        return
    print("[コールドロード] モデル未常駐からの初回 1 発")
    print(f"  load        : {cold.load_ms:>9.0f} ms")
    print(f"  prefill     : {cold.prefill_ms:>9.0f} ms ({cold.prompt_tokens} tok)")
    print(
        f"  first-token : {cold.first_token_ms:>9.0f} ms  <- 常駐が切れた直後はこれだけ待たされる"
    )
    print(f"  decode      : {cold.decode_ms:>9.0f} ms")
    if cold.load_ms < 100.0:
        print("  注意: load が短すぎる。アンロードが効かず本当はウォームだった可能性がある")
    elif cold.first_token_ms > 5000.0:
        print(
            "  注意: 常駐が切れた瞬間に体験が破綻する。keep_alive 常駐と起動時ウォームアップは必須"
        )
    print()


def print_budget(by_condition: dict[str, list[Sample]], budget_ms: float) -> str:
    """予算に対する LLM の取り分を出し、go/no-go を返す。

    判定は定常状態で行う。本番の大半はそこにいるからである。prefix cache が
    外れた回とコールドは、設計で潰す対象として別枠に出す。

    Args:
        by_condition: 条件別サンプル。
        budget_ms: wake から応答開始までの許容(ms)。

    Returns:
        ``GO`` / ``CAUTION`` / ``NO-GO`` のいずれか。
    """
    samples = _steady(by_condition, PRIMARY_CONDITION)
    if not samples:
        print("判定不能: 代表条件のサンプルが無い")
        return "NO-GO"

    first_token = _median_of(samples, "first_token_ms")
    decode_tps = _median_of(samples, "decode_tok_per_s")
    decode_ms = _median_of(samples, "decode_ms")
    green_ms = budget_ms * FIRST_TOKEN_GREEN_RATIO
    yellow_ms = budget_ms * FIRST_TOKEN_YELLOW_RATIO
    one_sentence_s = 40.0 / decode_tps if decode_tps else float("nan")

    print(f"[{budget_ms:.0f} ms 予算の内訳] 代表条件 = {PRIMARY_CONDITION} の定常状態(中央値)")
    print(
        f"  LLM first-token (load+prefill) : {first_token:>8.0f} ms  "
        f"({first_token / budget_ms * 100:.1f}% を消費)"
    )
    print(
        f"  応答を出し切るまで (+decode)    : {first_token + decode_ms:>8.0f} ms  "
        f"({(first_token + decode_ms) / budget_ms * 100:.1f}%)"
    )
    print(f"  STT 確定 + TTS 初音 + 配線 の残り: {budget_ms - first_token:>8.0f} ms")
    print(
        f"  decode                          : {decode_tps:>8.1f} tok/s  "
        f"(1 文=約 40 tok なら {one_sentence_s:.2f} 秒)"
    )
    print()

    reasons: list[str] = []
    if first_token <= green_ms and decode_tps >= DECODE_GREEN_TPS:
        verdict = "GO"
        reasons.append(f"first-token {first_token:.0f} ms <= 緑基準 {green_ms:.0f} ms")
        reasons.append(f"decode {decode_tps:.1f} tok/s >= 緑基準 {DECODE_GREEN_TPS:.0f} tok/s")
    elif first_token <= yellow_ms and decode_tps >= DECODE_YELLOW_TPS:
        verdict = "CAUTION"
        reasons.append(
            f"first-token {first_token:.0f} ms は黄域 (緑 {green_ms:.0f} / 黄 {yellow_ms:.0f} ms)"
        )
        reasons.append(f"decode {decode_tps:.1f} tok/s は黄域 (緑 {DECODE_GREEN_TPS:.0f} tok/s)")
    else:
        verdict = "NO-GO"
        reasons.append(
            f"first-token {first_token:.0f} ms / decode {decode_tps:.1f} tok/s が黄域を外れた"
        )
        reasons.append("num_ctx を下げる、ツールを減らす、モデルを小さくするのいずれかを検討")

    print(f"[判定] {verdict}  (定常状態のみ。コールドと cache ミスは上の別枠を見ること)")
    for reason in reasons:
        print(f"  - {reason}")
    return verdict


def write_csv(
    path: pathlib.Path,
    samples: list[Sample],
    fp: dict[str, str],
    model: str,
    num_predict: int,
    keep_alive: str,
) -> None:
    """計測結果とフィンガープリントを CSV に書く。

    後から別マシン・別バージョンの結果と突き合わせるため、環境と推論パラメータを
    全行に持たせる(行だけ切り出しても素性が分かるようにする)。
    """
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    fixed = {
        "model": model,
        "ollama_version": fp["ollama_version"],
        "gpu": fp["gpu"],
        "temperature": 0.0,
        "num_predict": num_predict,
        "think": False,
        "keep_alive": keep_alive,
        "context_length_env": fp["context_length_env"],
        "tools_count": len(TOOLS),
        "system_prompt_chars": len(SYSTEM_PROMPT),
        "measured_at": stamp,
    }
    rows = [{**asdict(s), **fixed} for s in samples]
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: 発話が日本語なので、Excel で開いたときに化けさせない。
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    side = path.with_suffix(".env.txt")
    side.write_text(
        "\n".join(
            [
                f"measured_at: {stamp}",
                f"model: {model}",
                f"ollama_version: {fp['ollama_version']}",
                f"gpu: {fp['gpu']}",
                f"OLLAMA_CONTEXT_LENGTH: {fp['context_length_env']}",
                f"OLLAMA_KEEP_ALIVE: {fp['keep_alive_env']}",
                f"OLLAMA_NUM_PARALLEL: {fp['num_parallel_env']}",
                "request: temperature=0.0 think=False "
                f"num_predict={num_predict} keep_alive={keep_alive}",
                f"tools: {len(TOOLS)} 個",
                f"system_prompt_chars: {len(SYSTEM_PROMPT)}",
                "",
                "--- ollama list ---",
                fp["raw_ollama_list"],
                "",
                "--- ollama ps (計測後) ---",
                _run_cmd(["ollama", "ps"]),
                "",
                "--- nvidia-smi ---",
                fp["raw_nvidia_smi"],
                "",
            ]
        ),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    """CLI エントリポイント。"""
    parser = argparse.ArgumentParser(
        description="prefill/decode を分離した音声用途レイテンシベンチ"
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"モデルタグ (既定: {DEFAULT_MODEL})"
    )
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="各条件の試行回数")
    parser.add_argument("--num-predict", type=int, default=DEFAULT_NUM_PREDICT, help="生成長の上限")
    parser.add_argument("--keep-alive", default=DEFAULT_KEEP_ALIVE, help="モデル常駐時間")
    parser.add_argument(
        "--budget-ms", type=float, default=DEFAULT_BUDGET_MS, help="wake→応答開始の許容 ms"
    )
    parser.add_argument("--skip-cold", action="store_true", help="アンロードせずウォームだけ測る")
    parser.add_argument("--out-dir", default=None, help="CSV の保存先 (既定: bench/results)")
    args = parser.parse_args(argv)

    fp = fingerprint()
    print(f"model={args.model}  ollama={fp['ollama_version']}  gpu={fp['gpu']}")
    print(
        f"tools={len(TOOLS)} 個  system_prompt={len(SYSTEM_PROMPT)} 文字  "
        f"temperature=0  num_predict={args.num_predict}  think=False  keep_alive={args.keep_alive}"
    )
    print(f"OLLAMA_CONTEXT_LENGTH={fp['context_length_env']}")
    if fp["raw_ollama_ps"].strip() and "100% GPU" not in fp["raw_ollama_ps"]:
        print("  警告: ollama ps に '100% GPU' が無い。CPU オフロードしていると数値が桁で変わる")
    print()

    samples: list[Sample] = []
    cold: Sample | None = None

    if not args.skip_cold:
        print("コールドロードを計測中(アンロード → 初回 1 発)...")
        unload(args.model)
        cold_cond = next(c for c in CONDITIONS if c.key == PRIMARY_CONDITION)
        try:
            cold = measure(
                args.model,
                cold_cond.utterances[0],
                with_tools=cold_cond.with_tools,
                num_predict=args.num_predict,
                keep_alive=args.keep_alive,
                condition=cold_cond.key,
                state=STATE_COLD,
                run_index=0,
            )
        except Exception as exc:  # noqa: BLE001 - 接続断は原因を出して止めたい
            print(f"エラー: Ollama への要求が失敗した ({exc.__class__.__name__}: {exc})")
            print("Ollama が起動しているか、モデルが pull 済みかを README の手順で確認すること")
            return 2
        samples.append(cold)

    # サーバ起動直後の 1 発だけ結果が揺れるという報告があるので、記録しない空打ちを挟む。
    print("ウォームアップ中...")
    try:
        measure(
            args.model,
            "ウォームアップ",
            with_tools=True,
            num_predict=args.num_predict,
            keep_alive=args.keep_alive,
            condition="warmup",
            state="warmup",
            run_index=0,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"エラー: Ollama への要求が失敗した ({exc.__class__.__name__}: {exc})")
        print("Ollama が起動しているか、モデルが pull 済みかを README の手順で確認すること")
        return 2

    by_condition: dict[str, list[Sample]] = {}
    for cond in CONDITIONS:
        print(f"計測中: {cond.key} ({cond.label}) x {args.runs}")
        cycle = itertools.cycle(cond.utterances)
        collected: list[Sample] = []
        for run_index in range(1, args.runs + 1):
            collected.append(
                measure(
                    args.model,
                    next(cycle),
                    with_tools=cond.with_tools,
                    num_predict=args.num_predict,
                    keep_alive=args.keep_alive,
                    condition=cond.key,
                    state=STATE_FIRST if run_index == 1 else STATE_STEADY,
                    run_index=run_index,
                )
            )
        by_condition[cond.key] = collected
        samples.extend(collected)
    print()

    print_cold(cold)
    print_first_run_table(by_condition)
    print_steady_table(by_condition)
    print_tool_cost(by_condition)
    verdict = print_budget(by_condition, args.budget_ms)

    truncated = [s for s in samples if s.done_reason == "length"]
    if truncated:
        print(
            f"  注意: {len(truncated)} 件が num_predict={args.num_predict} で打ち切られた"
            "(done_reason=length)。その行の decode_ms は上限まで生成した時間である"
        )
    missing = [s for s in samples if not s.prompt_tokens]
    if missing:
        print(
            f"  注意: {len(missing)} 件で prompt_tokens が取れていない。"
            "prefix cache 命中時にこのフィールドは消えるため prefill の解釈に注意"
        )

    out_dir = (
        pathlib.Path(args.out_dir) if args.out_dir else pathlib.Path(__file__).parent / "results"
    )
    # モデルタグの ':' は Windows のファイル名に使えない。
    safe_model = args.model.replace(":", "-").replace("/", "-").replace("\\", "-")
    out = out_dir / f"{safe_model}_{dt.datetime.now():%Y%m%d-%H%M%S}.csv"
    write_csv(out, samples, fp, args.model, args.num_predict, args.keep_alive)
    print(f"\n保存: {out}")
    print(f"      {out.with_suffix('.env.txt')}")

    return 0 if verdict != "NO-GO" else 1


if __name__ == "__main__":
    sys.exit(main())
