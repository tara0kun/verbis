"""Ollama を叩く薄いラッパ。

このモジュールが引き受けるのは 3 つだけ。

1. 推論パラメータを毎リクエスト明示的にピン留めして、評価を再現可能にする
2. ナノ秒で返るメトリクスを prefill / decode に分けてミリ秒へ直す
3. tool_calls の round-trip を回す

応答の生 dict をそのまま返し、判定や整形は呼び出し側(eval / bench)に任せる。
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from typing import Any

from ollama import Client

from jarvis.tools import call_tool

__all__ = [
    "DEFAULT_MODEL",
    "DETERMINISTIC_OPTIONS",
    "chat",
    "chat_with_tools",
    "get_client",
    "loaded_models",
    "metrics",
    "metrics_extended",
    "stream_chat",
    "unload",
    "warmup",
]

DEFAULT_MODEL = "qwen3.5:4b"

DEFAULT_HOST = os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"

_NS_PER_MS = 1_000_000
_NS_PER_S = 1_000_000_000

# qwen3.5:4b は Modelfile 側に temperature 1 / top_p 0.95 / top_k 20 /
# presence_penalty 1.5 を同梱しており、リクエストで上書きしない限り効き続ける。
# temperature だけ 0 にしても top_k や presence_penalty が残るため、
# 決定性に関わるキーは全部ここで明示する。num_ctx を固定しないと出力が揺れる
# 報告があるので(ollama#5321)これも含める。
DETERMINISTIC_OPTIONS: dict[str, Any] = {
    "temperature": 0.0,
    "top_k": 1,
    "top_p": 1.0,
    "min_p": 0.0,
    "seed": 0,
    "repeat_penalty": 1.0,
    "repeat_last_n": 64,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "num_ctx": 4096,
}

_client: Client | None = None


def get_client() -> Client:
    """プロセス内で使い回す Client を返す。

    遅延生成にしているのは、import した時点では Ollama が動いていなくても
    構わないようにするため(テスト収集やスキーマ検査だけしたい場合がある)。
    """
    global _client
    if _client is None:
        _client = Client(host=DEFAULT_HOST)
    return _client


def build_options(
    temperature: float = 0.0,
    num_predict: int = 256,
    **overrides: Any,
) -> dict[str, Any]:
    """実際に送る options を組み立てる。

    ベースライン記録にはこの戻り値をそのまま残すこと。
    どのパラメータで測ったか分からない数字は後から比較できない。

    Args:
        temperature: 0.0 で greedy。
        num_predict: 生成トークン数の上限。
        **overrides: num_ctx などの追加上書き。

    Returns:
        Ollama の options に渡す dict。
    """
    options = dict(DETERMINISTIC_OPTIONS)
    options["temperature"] = temperature
    options["num_predict"] = num_predict
    options.update(overrides)
    return options


def chat(
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.0,
    num_predict: int = 256,
    think: bool = False,
    keep_alive: str = "30m",
    **options: Any,
) -> dict:
    """1 ターン分の chat を実行し、生レスポンスを dict で返す。

    Args:
        model: モデルタグ。例: "qwen3.5:4b"。
        messages: role/content の dict 列。
        tools: Ollama tools 形式のスキーマ列。
        temperature: 0.0 で greedy。
        num_predict: 生成トークン数の上限。
        think: 思考モード。音声用途では初回トークン遅延を抑えるため False。
        keep_alive: モデル常駐時間。"0" で即アンロード、"-1" で無期限。
        **options: num_ctx など options の追加上書き。

    Returns:
        ChatResponse を dict 化したもの。message / total_duration /
        prompt_eval_* / eval_* を含み、JSON 化可能。
    """
    # think は options ではなくトップレベルのパラメータ。options に入れても
    # 無視されるので注意。
    response = get_client().chat(
        model=model,
        messages=messages,
        tools=tools,
        stream=False,
        think=think,
        options=build_options(temperature, num_predict, **options),
        keep_alive=keep_alive,
    )
    return response.model_dump()


def stream_chat(
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.0,
    num_predict: int = 256,
    think: bool = False,
    keep_alive: str = "30m",
    **options: Any,
) -> Iterator[dict]:
    """chat をストリーミングで実行し、チャンクを dict で逐次返す。

    音声用途で本当に効く TTFT は「発話終了から最初の音が出るまで」であり、
    prompt_eval_duration はその一部でしかない。実測するには最初に content が
    載ったチャンクの到着時刻を呼び出し側で取る必要があるため、ここでは
    生チャンクを流すだけにする。メトリクスは done=True の最終チャンクに載る。

    Yields:
        ChatResponse チャンクを dict 化したもの。
    """
    stream = get_client().chat(
        model=model,
        messages=messages,
        tools=tools,
        stream=True,
        think=think,
        options=build_options(temperature, num_predict, **options),
        keep_alive=keep_alive,
    )
    for chunk in stream:
        yield chunk.model_dump()


def chat_with_tools(
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    max_rounds: int = 3,
    tool_impls: dict[str, Callable[..., str]] | None = None,
    on_tool_start: Callable[[str, dict], None] | None = None,
    **kwargs: Any,
) -> dict:
    """tool_calls の round-trip を回して最終応答まで進める。

    モデルが tool_calls を返す限り、実装を呼んで role="tool" で結果を戻し、
    再度 chat する。max_rounds で打ち切るのは、ツールを呼び続けて止まらない
    ケースを評価で検出可能にするため(無限ループにして測定を止めない)。

    Args:
        model: モデルタグ。
        messages: 初期メッセージ列。呼び出し側のリストは変更しない。
        tools: 渡すツールスキーマ。None なら tool 無しの単発 chat と同じ。
        max_rounds: chat を呼ぶ最大回数。
        tool_impls: 関数名 -> 実装。差し替えるとテストで実 I/O を切れる。
            既定の None のときだけ tools.call_tool を通り、ツールの例外は
            文字列に畳まれる。差し替えた場合の例外はそのまま送出されるので、
            テスト側で意図した失敗を握り潰さずに済む。
        on_tool_start: ツールを実行する直前に (関数名, 引数) で呼ばれる。
            web_search は実測 1.1〜5.2 秒と変動が大きく、その間ずっと無音になる。
            呼び出し側がここで「お調べします」と先に発話して間を埋められるようにしている。
            例外は握り潰す。つなぎの発話の失敗で本筋を止めない。
        **kwargs: chat() にそのまま渡す(temperature, num_predict, think 等)。

    Returns:
        以下のキーを持つ dict。

        content: 最終応答の本文。
        response: 最終ターンの生レスポンス dict。
        messages: tool 結果まで含む全履歴。
        tool_calls: {"name", "arguments", "result", "round"} の列。
        tool_names: 呼ばれた関数名の列(判定用の近道)。
        rounds: chat を呼んだ回数。
        truncated: max_rounds に達してもなお tool_calls が続いていたか。
    """
    history: list[dict] = list(messages)
    calls: list[dict[str, Any]] = []
    response: dict = {}
    truncated = False
    rounds = 0

    for round_index in range(1, max_rounds + 1):
        rounds = round_index
        response = chat(model, history, tools=tools, **kwargs)
        message = response.get("message") or {}
        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            break

        # assistant の tool_calls を履歴に残さないとモデルが自分の要求を
        # 見失う。dict のまま append できることは実測で確認済み。
        history.append(message)

        for tool_call in tool_calls:
            function = tool_call.get("function") or {}
            name = function.get("name") or ""
            arguments = dict(function.get("arguments") or {})

            if on_tool_start is not None:
                try:
                    on_tool_start(name, arguments)
                except Exception:  # noqa: BLE001 - つなぎの発話で本筋を止めない
                    pass

            if tool_impls is None:
                result = call_tool(name, arguments)
            else:
                impl = tool_impls.get(name)
                result = (
                    impl(**arguments) if impl is not None else f"unknown tool: {name}"
                )

            calls.append(
                {
                    "name": name,
                    "arguments": arguments,
                    "result": result,
                    "round": round_index,
                }
            )
            history.append({"role": "tool", "tool_name": name, "content": str(result)})
    else:
        truncated = True

    final_message = response.get("message") or {}
    return {
        "content": final_message.get("content") or "",
        "response": response,
        "messages": history,
        "tool_calls": calls,
        "tool_names": [c["name"] for c in calls],
        "rounds": rounds,
        "truncated": truncated,
    }


def metrics(resp: dict) -> dict:
    """生レスポンスから prefill / decode を分けたメトリクスを取り出す。

    Ollama の duration は全てナノ秒なので 1e6 で割ってミリ秒にする。

    prompt_tokens が None になることがあるのは仕様。同じプロンプトを繰り返すと
    prefix cache が効いて prompt_eval_count がレスポンスから消える。0 埋めせず
    None のまま返し、キャッシュヒットを取り違えないようにする。

    Args:
        resp: chat() が返した dict。

    Returns:
        prefill_ms, decode_ms, total_ms, prompt_tokens, completion_tokens,
        tok_per_s の 6 キー。tok_per_s は decode の実効スループット
        (completion_tokens / decode 秒)。
    """
    prompt_tokens = resp.get("prompt_eval_count")
    completion_tokens = resp.get("eval_count")
    prefill_ns = resp.get("prompt_eval_duration") or 0
    decode_ns = resp.get("eval_duration") or 0
    total_ns = resp.get("total_duration") or 0

    tok_per_s: float | None = None
    if completion_tokens and decode_ns:
        tok_per_s = completion_tokens / (decode_ns / _NS_PER_S)

    return {
        "prefill_ms": prefill_ns / _NS_PER_MS,
        "decode_ms": decode_ns / _NS_PER_MS,
        "total_ms": total_ns / _NS_PER_MS,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tok_per_s": tok_per_s,
    }


def metrics_extended(resp: dict) -> dict:
    """metrics() に、ベースライン記録用の内訳を足したもの。

    load_ms が大きい行はモデルがアンロードされていた回で、常駐時の数字と
    混ぜると decode スループットの比較が壊れる。overhead_ms が大きい場合は
    計測外のどこか(HTTP やテンプレート適用)に時間が逃げている。

    Args:
        resp: chat() が返した dict。

    Returns:
        metrics() の 6 キーに load_ms / ttft_proxy_ms / prefill_tok_per_s /
        overhead_ms / model / done_reason を足した dict。
    """
    base = metrics(resp)
    load_ns = resp.get("load_duration") or 0
    prefill_ns = resp.get("prompt_eval_duration") or 0
    decode_ns = resp.get("eval_duration") or 0
    total_ns = resp.get("total_duration") or 0
    prompt_tokens = resp.get("prompt_eval_count")

    prefill_tok_per_s: float | None = None
    if prompt_tokens and prefill_ns:
        prefill_tok_per_s = prompt_tokens / (prefill_ns / _NS_PER_S)

    return {
        **base,
        "load_ms": load_ns / _NS_PER_MS,
        # 真の TTFT ではない近似。実測するなら stream_chat を使う。
        "ttft_proxy_ms": (load_ns + prefill_ns) / _NS_PER_MS,
        "prefill_tok_per_s": prefill_tok_per_s,
        "overhead_ms": (total_ns - load_ns - prefill_ns - decode_ns) / _NS_PER_MS,
        "model": resp.get("model"),
        "done_reason": resp.get("done_reason"),
    }


def measure_ttft(
    model: str,
    messages: list[dict],
    **kwargs: Any,
) -> tuple[float, dict]:
    """最初に本文が届くまでの実時間を秒で測る。

    Args:
        model: モデルタグ。
        messages: メッセージ列。
        **kwargs: stream_chat() に渡す。

    Returns:
        (TTFT 秒, 最終チャンク dict)。本文が一度も来なければ TTFT は nan。
    """
    started = time.perf_counter()
    ttft = float("nan")
    seen_content = False
    last: dict = {}

    for chunk in stream_chat(model, messages, **kwargs):
        last = chunk
        message = chunk.get("message") or {}
        if not seen_content and message.get("content"):
            ttft = time.perf_counter() - started
            seen_content = True

    return ttft, last


def warmup(model: str, keep_alive: str = "30m",
           num_gpu: int | None = None, num_ctx: int | None = None) -> dict:
    """評価前に 1 回投げてモデルを載せる。

    サーバ起動後の初回だけ出力が揺れるという報告があるため、ベースラインの
    1 件目を捨て問にしないよう明示的に温める。

    Args:
        model: 温めるモデル。
        keep_alive: 載せておく時間。
        num_gpu: GPU に載せる層の数。**0 で CPU に置く。**
            置き場所が本番と違うと温めた意味がない(載せ直しになる)。
        num_ctx: 文脈長。**本番と違うと載せ直しになる**ので、温める側と
            使う側で必ず合わせること。None なら `DETERMINISTIC_OPTIONS`
            の 4096。
    """
    extra: dict[str, Any] = {}
    if num_gpu is not None:
        extra["num_gpu"] = num_gpu
    if num_ctx is not None:
        extra["num_ctx"] = num_ctx
    return chat(
        model,
        [{"role": "user", "content": "ok"}],
        num_predict=1,
        keep_alive=keep_alive,
        **extra,
    )


def loaded_models() -> list[str]:
    """いま載っているモデルの名前。取れなければ空。

    **2 つ載るかどうかで体験が変わる。** ゲーム支援は視覚と対話を交互に
    呼ぶので、片方しか載らない機械では毎回入れ替わり、聞いてから返るまで
    13.5 秒かかる(両方載れば 4.2 秒。2026-09-12 の実測)。
    """
    try:
        listed = get_client().ps()
    except Exception:  # noqa: BLE001 — 取れないことは異常ではない
        return []
    models = getattr(listed, "models", None)
    if models is None and isinstance(listed, dict):
        models = listed.get("models", [])
    out = []
    for entry in models or []:
        name = getattr(entry, "model", None)
        if name is None and isinstance(entry, dict):
            name = entry.get("model") or entry.get("name")
        if name:
            out.append(name)
    return out


def unload(model: str) -> dict:
    """モデルをアンロードする。

    コールドの prefill を正直に測る前に呼ぶ。

    keep_alive に文字列ではなく数値 0 を渡すのは、公式が即アンロードとして
    示している値がこれだから。"0" のような単位なしの文字列がサーバ側の
    duration パースを通るかに依存したくない。
    """
    response = get_client().chat(model=model, messages=[], keep_alive=0)
    return response.model_dump()
