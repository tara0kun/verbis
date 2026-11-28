"""Jarvis を HTTP から使えるようにする。**この端末の中だけで。**

なぜ要るのか
------------
いまの入口は `jarvis.cli`(対話 REPL)だけで、**他のプログラムから呼べない。**
人格・道具・記憶を通した応答は `jarvis.client.chat_with_tools` が作っているのに、
その手前に CLI の表示と音声が張り付いている。

ここは**その中核だけを HTTP に出す**層。CLI と同じ `chat_with_tools` を呼ぶので、
**API と対話で挙動がずれない。**

外に出さない
------------
既定で **127.0.0.1 にだけ bind する。** `jarvis/web.py` と同じ方針。

**認証は無い。** localhost 限定だから成立している設計であって、
`--host 0.0.0.0` を付けるとその前提が崩れる。付けるときは警告を出すが、
**それで安全になるわけではない**。同じ LAN の誰でも、この端末の記憶を読み、
タイマーを立て、ウェブ検索を走らせられる状態になる。

状態を持つ道具の扱い
--------------------
`remember_fact` / `set_timer` / `cancel_timer` は**実際の状態を変える**。
記憶は SQLite に残り、タイマーは本当に鳴る。API から叩けるということは、
呼び出し側のバグがそのまま生活に出るということでもある。

**そのために `main()` で 4 つの初期化を呼ぶ。**`jarvis/cli.py` と同じもので、
2026-09-05 まで 1 つも呼んでいなかった。docstring に「API と対話で挙動が
ずれない」と書きながら 4 つずれていた:

    weather.set_live       未呼び出しだと**偽の予報を事実として断言する**
    set_live_search        未呼び出しだと常に「未接続」
    memory.set_db_path     未呼び出しだと `:memory:`。**プロセス終了で消える**
    timers.set_notifier    未設定だと**永久に鳴らない**

`--read-only` を付けると、状態を変える操作が通らなくなる。
**試しに繋いでみる段階では、こちらを既定にしたほうがよい。**

**やり方は「道具を隠す」ではなく「道具に断らせる」。** スキーマには全部残し、
書き込み系の実装だけを「無効です」と返すものに差し替える。実測(2026-09-04)で
2 段階に分かった。

    1. 隠すだけでは止まらない。set_timer を渡していないのにモデルが呼び、
       **引数名を間違えていたから失敗しただけ**だった
    2. 隠すと今度は捏造する。「覚えといて」に対し道具を呼ばずに
       「覚えました。」と答えた(記憶件数は 0)

`check_physical_state` を足して捏造を 0 件にしたのと同じ形で、
**権限は環境の属性であってモデルの属性ではない。**
契約は `eval/test_api.py` が固定している。

会話の続きは呼び出し側が持つ
----------------------------
サーバーはセッションを持たない。`messages` を毎回まるごと受け取る。
**サーバーが会話状態を持つと、誰の会話かを区別する話が必ず出てくる**ので、
localhost 前提のいまは持たせない。

使い方:
    python -m jarvis.api                    # 127.0.0.1:8770
    python -m jarvis.api --read-only        # 状態を変える道具を外す
    python -m jarvis.api --model jarvis-v11

PowerShell 5.1 の `curl` は `Invoke-WebRequest` の別名なので `curl.exe` と書くこと。
日本語を送るときは UTF-8 のバイト列にしてから渡す(README の決まり 6 と同じ罠)。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Final

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import client as llm  # noqa: E402
from jarvis import memory, timers, weather  # noqa: E402
from jarvis import tools as tool_mod  # noqa: E402
from jarvis.web import local_only  # noqa: E402
from jarvis.persona import SYSTEM_PROMPT  # noqa: E402

__all__ = ["DEFAULT_PORT", "Handler", "build_messages", "respond"]

#: `jarvis.web` が 8765 なので隣を使う。
DEFAULT_PORT: Final[int] = 8770
LOCAL_HOST: Final[str] = "127.0.0.1"

#: 1 リクエストで受ける履歴の上限。**無制限にしない。**
#: 道具 11 個でプレフィックスが約 2,500 tok あり、そこに長い履歴が乗ると
#: num_ctx を超えて黙って切り詰められる(切り詰められるのは末尾 = 最新の発話)。
MAX_HISTORY: Final[int] = 40

_settings: dict[str, Any] = {"model": "jarvis-v18", "read_only": False, "max_rounds": 3}


def build_messages(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """リクエストから messages 列を組む。

    `messages` をそのまま受けるか、`message` 1 つだけ受けるかの両方に対応する。
    **SYSTEM は常にこちらで付ける。** 呼び出し側に人格を差し替えさせない
    (差し替えられると、評価してある挙動と別物になる)。
    """
    given = payload.get("messages")
    if isinstance(given, list) and given:
        turns = [m for m in given if isinstance(m, dict) and m.get("role") != "system"]
    else:
        text = str(payload.get("message") or "").strip()
        if not text:
            raise ValueError("message か messages が要る")
        turns = [{"role": "user", "content": text}]
    if len(turns) > MAX_HISTORY:
        turns = turns[-MAX_HISTORY:]
    return [{"role": "system", "content": SYSTEM_PROMPT}, *turns]


def respond(payload: dict[str, Any]) -> dict[str, Any]:
    """1 ターン処理して返す。**CLI と同じ `chat_with_tools` を通す。**"""
    messages = build_messages(payload)
    model = str(payload.get("model") or _settings["model"])
    tools = tool_mod.TOOLS
    impls = None
    if _settings["read_only"]:
        # **道具はスキーマから外さない。外すと捏造する。**
        #
        # 実測(2026-09-04)で 2 段階に分かって、2 回設計を変えている。
        #
        # 1. 外すだけでは止まらない。set_timer を渡していないのにモデルが呼び、
        #    引数名を間違えていたから失敗しただけだった。**正しければ本当に鳴る。**
        #    -> 許可リストを実行側にも置いた
        # 2. すると今度は「父の誕生日は3月12日。覚えといて」に対して
        #    **道具を呼ばずに「覚えました。」と答えた**(記憶件数は 0)。
        #    README が 2/8 -> 8/8 に直した「保存していないのに覚えたと言う」の再発。
        #
        # したがって**スキーマには残し、実装が断る**。モデルは「できなかった」と
        # いう結果を受け取れるので、正直に伝えられる。
        # `check_physical_state` を足して捏造を 0 にしたのと同じ形で、
        # **観測や権限は環境の属性であってモデルの属性ではない。**
        impls = {
            name: (
                (lambda _n=name, **kw: tool_mod.call_tool(_n, kw))
                if name in tool_mod.READ_ONLY_TOOLS
                else (lambda **_kw: "この API は読み取り専用で、状態を変える操作は無効です")
            )
            for name in tool_mod.TOOL_IMPLS
        }

    started = time.perf_counter()
    resp = llm.chat_with_tools(model, messages, tools=tools, tool_impls=impls,
                               max_rounds=int(_settings["max_rounds"]))
    elapsed = (time.perf_counter() - started) * 1000
    calls = resp.get("tool_calls") or []
    return {
        "reply": (resp.get("content") or "").strip(),
        "model": model,
        "tools": [
            {"name": c.get("name"), "arguments": c.get("arguments"),
             "result": str(c.get("result") or "")}
            for c in calls
        ],
        # **道具のやり取りを呼び出し側に返す。**(レビュー F-3・2026-10-31)
        # 返していたのは `reply` と `tools`（名前・引数・結果）だけで、
        # **呼び出し側が次のターンの履歴を組むと assistant 側が本文だけに
        # なる。** これは 2026-08-25 に CLI で直した形そのもので、
        # 「保存せずに覚えましたと言う」の**真因**だった
        # （最終応答だけ残すと v11 は 2/8）。**同じ穴を HTTP の口に
        # 残していた。**
        #
        # **そのまま次の `messages` に渡せる形**で返す。`tools` は人が読む
        # ための要約なので残す（役割が違う）。
        "messages": list(resp.get("messages") or messages),
        "rounds": resp.get("rounds"),
        # **道具を呼び続けて打ち切られたかどうかは隠さない。**
        # 途中で止めた応答を「完成した答え」として返すと、呼び出し側が判断を誤る。
        "truncated": bool(resp.get("truncated")),
        "elapsed_ms": round(elapsed, 1),
    }


def _announce_timer(label: str, minutes: int) -> None:
    """タイマーが切れたことを知らせる。

    **API には音も画面も無い。** それでも `set_notifier` を設定しないと
    見張りスレッドが `continue` するだけで**永久に鳴らない**ので、
    せめてサーバーの標準出力に出す。呼び出し側は `check_timer` で拾える。
    """
    what = f"「{label}」の" if label else ""
    print(f"\a[タイマー] {what}{minutes}分が経ちました", flush=True)


class Handler(BaseHTTPRequestHandler):
    """localhost 限定の薄い HTTP 層。"""

    def log_message(self, *args: Any) -> None:  # noqa: D102
        pass  # 発話が入るのでアクセスログは残さない。jarvis/web.py と同じ。

    def _json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802, D102
        # **読む口も断る。** 理由は `jarvis/web.py` の `do_GET` に書いた
        # (DNS 再束縛は読み取りにも効く)。ここが返すのはモデル名と
        # 道具の一覧で、**何ができる口なのかを外から測れてしまう。**
        refused = local_only(self.headers)
        if refused is not None:
            self._json({"error": refused}, 403)
            return
        if self.path == "/v1/health":
            self._json({
                "ok": True,
                "model": _settings["model"],
                "read_only": _settings["read_only"],
                "tools": sorted(
                    t["function"]["name"] for t in tool_mod.TOOLS
                    if not _settings["read_only"]
                    or t["function"]["name"] in tool_mod.READ_ONLY_TOOLS
                ),
            })
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802, D102
        # **この端末の外からの POST を断る。**
        # 検査は `jarvis.web.local_only` に置いてある — **同じ検査を 2 か所に
        # 書けば必ずずれる。** bind が localhost でも、利用者が開いている
        # ページの JavaScript はその人のブラウザから localhost を叩ける。
        refused = local_only(self.headers)
        if refused is not None:
            # **本体を読み捨ててから返す。** 読まずに応答を書くと、
            # 接続が途中で切れてクライアントには ConnectionAborted しか
            # 見えない(Windows で実測)。断った理由が相手に届かなくなる。
            try:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
            except (ValueError, OSError):
                pass
            self._json({"error": refused}, 403)
            return
        if self.path != "/v1/chat":
            self._json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > 256_000:
            self._json({"error": "payload が大きすぎる"}, 413)
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            self._json({"error": f"JSON として読めない: {exc}"}, 400)
            return
        if not isinstance(payload, dict):
            self._json({"error": "オブジェクトを送ること"}, 400)
            return
        try:
            self._json(respond(payload))
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001 — 1 リクエストで落とさない
            # **例外の中身は返す。** localhost の開発用途で、隠すと原因が分からない。
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def main(argv: list[str] | None = None) -> int:
    """API を立てる。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default=LOCAL_HOST,
                        help="既定は 127.0.0.1。変えると外から届くようになる")
    parser.add_argument("--model", default="jarvis-v18")
    parser.add_argument("--read-only", action="store_true",
                        help="状態を変える操作を通さない(記憶・タイマー)")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--no-search", action="store_true",
                        help="ウェブ検索と天気の実取得を切る。**切ると天気は"
                             "『確認できなかった』を返す**(推測では答えない)")
    parser.add_argument("--memory-db", default="",
                        help="記憶の保存先(既定は data/memory/facts.db)。"
                             "--read-only のときは触らない")
    args = parser.parse_args(argv)

    _settings.update(model=args.model, read_only=args.read_only,
                     max_rounds=args.max_rounds)

    # **道具の初期化。`jarvis/cli.py` と同じことをする。**
    #
    # 2026-09-05 まで、この 4 つを 1 つも呼んでいなかった。docstring に
    # 「**API と対話で挙動がずれない**」と書きながら、4 つずれていた。
    #
    #   weather.set_live      未呼び出しだと `_WEATHER_STUB` が返る。
    #                         **「東京の今日は晴れ時々くもり、最高28度…」を
    #                         事実として断言する。** 取れなかったとは言わない。
    #                         `web_search` は正しく「確認できていない」と返すのに、
    #                         天気だけが嘘をついていた
    #   set_live_search       未呼び出しだと常に「未接続」。こちらは正直なので実害は小
    #   memory.set_db_path    未呼び出しだと `:memory:`。**プロセス終了で消える。**
    #                         CLI の `facts.db` とも別物で、ダッシュボードにも出ない
    #   timers.set_notifier   未設定だと見張りスレッドが `continue` するだけで、
    #                         **タイマーが永久に鳴らない**
    tool_mod.set_live_search(not args.no_search)
    weather.set_live(not args.no_search)
    # **擬似データも止める。**(レビュー F-1) `set_live(False)` だけでは
    # 擬似データが本物の予報として返り、下の起動表示（「確認できなかったを
    # 返します」）と食い違っていた。
    weather.set_stub(not args.no_search)
    if not args.read_only:
        memory.set_db_path(args.memory_db or memory.DEFAULT_DB_PATH)
        timers.set_notifier(_announce_timer)
        # **保存先を指すのを忘れると、再起動でタイマーが黙って消える。**
        # `set_notifier` のあとに `restore()` を呼ぶ順序も要る。
        # 先に呼ぶと、停止中に時間になっていたぶんを知らせる相手がいない。
        timers.set_store_path(timers.DEFAULT_STORE_PATH)
        for line in timers.restore():
            print(line)
        timers.start()

    print(f"http://{args.host}:{args.port}/v1/chat")
    print(f"  版 {args.model} / 道具 "
          f"{'読み取り専用のみ' if args.read_only else '全部(記憶とタイマーを含む)'}")
    if args.host != LOCAL_HOST:
        print()
        print(f"  \x1b[33m警告: {args.host} で待ち受けます。**認証はありません。**\x1b[0m")
        print("  \x1b[33m届く範囲の誰でも、記憶を読み、タイマーを立て、"
              "検索を走らせられます。\x1b[0m")
    elif not args.read_only:
        print(f"  記憶は {memory.get_db_path()} に**実際に残ります**。"
              "タイマーも実際に動きます。")
        print("  試すだけなら --read-only を付けること。")
    else:
        print("  --read-only: 記憶とタイマーは変わりません"
              "(道具は渡しますが、実装が断ります)。")
    if args.no_search:
        print("  --no-search: 天気と検索は「確認できなかった」を返します。")

    server = HTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n終了します")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
