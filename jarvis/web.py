"""手元で開くダッシュボード。失敗を見て、直したものに印をつける。

なぜ要るのか
------------
`jarvis/journal.py` で失敗した会話を集めるようにしたが、
**溜めるだけでは意味がない。見て直さないと的にならない。**
ここはその「見る」側。

    /bad で印をつけた会話    → 一覧して、対応したら消し込む
    評価の推移               → 63 個溜まった CSV を並べて、上がったか下がったか
    いまの状態               → 記憶の件数、動いているタイマー

外に出さない
------------
中身は生活の生ログそのもの。**127.0.0.1 にだけ bind する。**
`0.0.0.0` にすると同じ LAN の誰でも読めてしまう。
外部の CDN も読まない(ページは自己完結)。

依存を増やさない
----------------
標準ライブラリの `http.server` だけで書く。FastAPI を入れるほどの規模ではないし、
このプロジェクトは「標準ライブラリで足りるなら標準を使う」方針。

使い方:
    python -m jarvis.web
    python -m jarvis.web --port 9000 --no-open
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import pathlib
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Final

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import journal, memory, timers, versus  # noqa: E402

#: **127.0.0.1 にだけ bind する。** 0.0.0.0 にすると同じ LAN の誰でも読める。
HOST: Final[str] = "127.0.0.1"
DEFAULT_PORT: Final[int] = 8765


def _eval_runs() -> list[dict[str, Any]]:
    """評価の履歴を新しい順に返す。CSV の passed 列を数えるだけ。"""
    runs = []
    for path in sorted(glob.glob(str(REPO / "eval" / "results" / "*.csv"))):
        name = pathlib.Path(path).stem
        if name.endswith(".meta"):
            continue
        try:
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
        except OSError:
            continue
        if not rows or "passed" not in rows[0]:
            continue
        passed = sum(1 for r in rows if str(r["passed"]).strip().lower() in ("true", "1"))
        kind = "probe" if name.startswith("probe-") else "golden"
        model = name.split("_")[0].removeprefix("probe-").removeprefix("hf-")
        runs.append({
            "name": name, "kind": kind, "model": model,
            "passed": passed, "total": len(rows),
            "rate": round(passed / len(rows), 3),
            "at": name.split("_")[-1] if "_" in name else "",
        })
    return sorted(runs, key=lambda r: r["at"], reverse=True)


def _bench_runs() -> list[dict[str, Any]]:
    runs = []
    for path in sorted(glob.glob(str(REPO / "bench" / "results" / "calcacc_*.csv"))):
        try:
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
        except OSError:
            continue
        if not rows or "correct" not in rows[0]:
            continue
        ok = sum(1 for r in rows if str(r["correct"]).strip().lower() in ("true", "1"))
        name = pathlib.Path(path).stem
        runs.append({"name": name, "passed": ok, "total": len(rows),
                     "rate": round(ok / len(rows), 3),
                     "at": name.split("_")[-1]})
    return sorted(runs, key=lambda r: r["at"], reverse=True)


def _state() -> dict[str, Any]:
    return {
        "memory": memory.count() if memory.is_persistent() else 0,
        "memory_enabled": memory.is_persistent(),
        # **別プロセスなので `active()` では見えない。**
        # ダッシュボードは長らくここで常に 0 件を出していた。
        # 保存を覗くだけにして、登録も通知もしない。
        "timers": timers.peek() or [
            {"label": t.label or "", "minutes": t.minutes,
             "remaining": round(t.remaining_seconds())}
            for t in timers.active()
        ],
        "journal": journal.summarize(),
    }


LOCAL_HOSTS: Final[frozenset[str]] = frozenset({
    "localhost", "127.0.0.1", "::1", "[::1]",
})


def local_only(headers: Any) -> str | None:
    """**この端末の中からの要求だけ通す。** 断る理由を返し、通せば None。

    2026-10-29 のコードレビューで実測された:

      `web.py` / `api.py` は Origin を検査せず、**外部サイトからの POST で
      記憶が消える**(`/api/forget`)。

    どちらも localhost に bind しているが、**bind は「他の機械から繋がらない」
    しか保証しない。** 利用者が開いているページの JavaScript は、その人の
    ブラウザから localhost を叩ける。だから 2 つ見る。

    - `Host` … DNS 再束縛を断る。攻撃者のドメインが 127.0.0.1 を指していても、
      ブラウザが送る Host はそのドメイン名になる
    - `Origin` … 別サイトからの POST を断る。ブラウザが付けるので偽装できない

    **`api.py` もここから使う。** 同じ検査を 2 か所に書けば必ずずれる
    (レビュー §4 の指摘と同じ型: 分割すると守っていた検査が黙って効かなくなる)。
    """
    from urllib.parse import urlsplit

    host = str(headers.get("Host") or "")
    if host.startswith("["):                 # [::1]:8765
        name = host.split("]")[0] + "]"
    else:
        name = host.rsplit(":", 1)[0] if ":" in host else host
    if name.lower() not in LOCAL_HOSTS:
        return f"Host がこの端末ではありません（{host or '空'}）"

    origin = str(headers.get("Origin") or "").strip()
    if origin and origin.lower() != "null":
        where = urlsplit(origin).hostname or ""
        if where.lower() not in LOCAL_HOSTS:
            return f"外のサイトからの要求です（Origin: {origin}）"
    return None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:  # noqa: D102
        pass  # アクセスログは出さない。中身が生活ログなので残さない。

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        # 外部に埋め込まれないようにする。
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: Any, status: int = 200) -> None:
        self._send(json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8", status)

    def do_GET(self) -> None:  # noqa: N802
        # **読む口も断る。**(2026-10-30) 守りは POST にしか掛かっていなかった。
        # だが `Host` の検査は**DNS 再束縛**を断るためのもので、それは
        # 読み取りにも効く — 攻撃者のドメインが 127.0.0.1 を指せば、
        # そのページから見てここは**同一オリジン**になり、**応答が読める。**
        #
        # 返しているものが重い: `/api/memories` は**記憶の中身**
        # (`fact` と `subject`)をそのまま返す。CLAUDE.md が「記憶の中身を
        # 文書に書かない」としている情報が、外のページから読める状態だった。
        #
        # **レビュー(§5 上位2)は POST しか挙げていなかった。** 挙がった分を
        # 直して済んだことにすると、**指摘の形が残り、穴が半分残る。**
        refused = local_only(self.headers)
        if refused is not None:
            self._json({"error": refused}, 403)
            return
        if self.path == "/":
            self._send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/compare":
            self._send(COMPARE_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/models":
            self._json(versus.available_models())
        elif self.path == "/api/journal":
            self._json([t.__dict__ for t in journal.load()])
        elif self.path == "/api/evals":
            self._json({"evals": _eval_runs(), "bench": _bench_runs()})
        elif self.path == "/api/memories":
            # **件数だけでは「間違って覚えた事実」に気づけない。**
            # ダッシュボードは長らく memory.count() の数字しか出しておらず、
            # 中身を見る口が無かった(2026-09-05 に気づいた)。
            self._json([
                {"id": f.id, "fact": f.fact, "subject": f.subject, "created": f.created}
                for f in (memory.all_facts() if memory.is_persistent() else [])
            ])
        elif self.path == "/api/state":
            self._json(_state())
        else:
            self._json({"error": "not found"}, 404)

#: localhost と見なす名前。**ここに無い相手は断る。**
    def _payload(self) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None

    def do_POST(self) -> None:  # noqa: N802
        # **この端末の外からの POST を断る。** 理由は `local_only` に。
        # `/api/forget` は記憶を消すので、ここが開いていると
        # 利用者が開いた別のサイトから消せる(2026-10-29 に実測された)。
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
        if self.path == "/api/forget":
            self._forget()
            return
        if self.path == "/api/compare":
            self._compare()
            return
        if self.path == "/api/verdict":
            self._verdict()
            return
        if self.path != "/api/resolve":
            self._json({"error": "not found"}, 404)
            return
        payload = self._payload()
        try:
            index = int((payload or {})["index"])
        except (ValueError, KeyError, TypeError):
            self._json({"error": "bad request"}, 400)
            return

        turns = journal.load()
        if not 0 <= index < len(turns):
            self._json({"error": "range"}, 400)
            return
        # 消さずに「対応済み」にする。**元の発話は残す** — 学習の材料なので。
        turns[index].failed = False
        turns[index].note = (turns[index].note + " [対応済み]").strip()
        journal._write_all(turns)
        self._json({"ok": True})

    def _forget(self) -> None:
        """記憶を 1 件だけ消す。**id を明示させる。**

        語で消すと「父の誕生日は3月12日」と「3月13日」のどちらが消えるか
        決まらない。**曖昧性の解消はモデルでも検索でもなく、人が番号で行う。**
        """
        payload = self._payload() or {}
        try:
            fact_id = int(payload["id"])
        except (KeyError, TypeError, ValueError):
            self._json({"error": "id を指定すること"}, 400)
            return
        if not memory.is_persistent():
            self._json({"error": "記憶が無効"}, 400)
            return
        target = next((f for f in memory.all_facts() if f.id == fact_id), None)
        if target is None:
            self._json({"error": f"番号 {fact_id} の記憶は無い"}, 404)
            return
        memory.forget(fact_id)
        self._json({"ok": True, "forgot": target.fact})

    def _compare(self) -> None:
        """同じ発話を複数の版にぶつける。**書き込み系の道具は実行しない。**"""
        payload = self._payload() or {}
        utterance = str(payload.get("utterance") or "").strip()
        models = [str(m) for m in (payload.get("models") or []) if m]
        if not utterance or not models:
            self._json({"error": "発話と版を指定すること"}, 400)
            return
        # 版を増やすほど直列に待つ。人が見る道具なので上限を切る。
        self._json({"results": versus.compare(utterance, models[:4])})

    def _verdict(self) -> None:
        """裁定を logs/versus.jsonl に追記する。**発話をそのまま残す。**"""
        payload = self._payload() or {}
        utterance = str(payload.get("utterance") or "").strip()
        if not utterance:
            self._json({"error": "bad request"}, 400)
            return
        versus.record_verdict(
            utterance, list(payload.get("results") or []),
            verdict=str(payload.get("verdict") or ""),
            note=str(payload.get("note") or ""),
        )
        self._json({"ok": True})


PAGE: Final[str] = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Jarvis</title>
<style>
:root{--bg:#fbfbfa;--fg:#1c1c1a;--dim:#6b6b66;--line:#e3e3df;--bad:#b4441f;--ok:#3d6b4a;--card:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#161614;--fg:#e8e6e1;--dim:#96938c;--line:#2e2c28;--bad:#e08a63;--ok:#8fbf9f;--card:#1e1c19}}
*{box-sizing:border-box}
body{margin:0;padding:24px;background:var(--bg);color:var(--fg);
 font:15px/1.7 -apple-system,"Hiragino Kaku Gothic ProN","Yu Gothic UI",sans-serif}
h1{font-size:19px;margin:0 0 4px}
h2{font-size:14px;margin:28px 0 10px;color:var(--dim);font-weight:600;letter-spacing:.04em}
.sub{color:var(--dim);font-size:13px;margin-bottom:20px}
.cards{display:flex;gap:10px;flex-wrap:wrap}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;min-width:120px}
.n{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}
.k{font-size:12px;color:var(--dim)}
.row{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:8px}
.row.bad{border-left:3px solid var(--bad)}
.u{font-weight:600}
.r{color:var(--dim);font-size:14px;margin-top:2px}
.meta{font-size:12px;color:var(--dim);margin-top:6px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.tag{border:1px solid var(--line);border-radius:99px;padding:1px 9px;font-size:11px}
button{font:inherit;font-size:12px;padding:3px 12px;border:1px solid var(--line);
 border-radius:99px;background:transparent;color:var(--fg);cursor:pointer}
button:hover{border-color:var(--fg)}
table{border-collapse:collapse;width:100%;font-size:13px}
td,th{text-align:left;padding:5px 10px 5px 0;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-weight:600}
.num{font-variant-numeric:tabular-nums;text-align:right}
.empty{color:var(--dim);font-size:14px;padding:14px 0}
.bar{height:6px;background:var(--line);border-radius:99px;overflow:hidden;width:110px;display:inline-block;vertical-align:middle}
.bar i{display:block;height:100%;background:var(--ok)}
</style></head><body>
<h1>Jarvis</h1>
<div class="sub">手元でだけ動いています。外には出ません。
 &nbsp;<a href="/compare">版くらべ &rarr;</a></div>
<div class="cards" id="cards"></div>

<h2>直すべき会話</h2>
<div id="fails"></div>

<h2>覚えていること</h2>
<div id="memories"></div>

<h2>評価の推移(新しい順)</h2>
<table id="evals"></table>

<script>
const $ = (id) => document.getElementById(id);
// 見て直すための画面なので、理由は日本語で出す。
const REASON_JA = {
  explicit: '本人が指摘',
  claim_mismatch: 'やったと言ったが道具を呼んでいない',
  tool_error: '道具が失敗',
  retry: '言い直された',
};
const esc = (s) => String(s ?? "").replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));

async function load() {
  const [state, journal, evals, memories] = await Promise.all([
    fetch("/api/state").then(r => r.json()),
    fetch("/api/journal").then(r => r.json()),
    fetch("/api/evals").then(r => r.json()),
    fetch("/api/memories").then(r => r.json()),
  ]);
  renderMemories(memories);

  const j = state.journal || {total:0, failed:0};
  $("cards").innerHTML = [
    ["会話の記録", j.total],
    ["直すべき", j.failed],
    ["覚えたこと", state.memory],
    ["動作中のタイマー", (state.timers || []).length],
  ].map(([k, n]) => `<div class="card"><div class="n">${n}</div><div class="k">${k}</div></div>`).join("");

  const bad = journal.map((t, i) => ({...t, i})).filter(t => t.failed).reverse();
  $("fails").innerHTML = bad.length ? bad.map(t => `
    <div class="row bad">
      <div class="u">${esc(t.user)}</div>
      <div class="r">${esc(t.response) || "(応答なし)"}</div>
      <div class="meta">
        <span class="tag">${esc(REASON_JA[t.reason] || t.reason)}</span>
        ${t.tools?.length ? `<span class="tag">${esc(t.tools.join(", "))}</span>` : ""}
        <span>${esc(t.at)}</span>
        ${t.note ? `<span>${esc(t.note)}</span>` : ""}
        <button onclick="resolve(${t.i})">対応した</button>
      </div>
    </div>`).join("")
    : `<div class="empty">ありません。対話中に <code>/bad</code> と入力すると、直前のやり取りをここに送れます。</div>`;

  const runs = [...(evals.evals || []), ...(evals.bench || []).map(b => ({...b, kind:"算術", model:"—"}))];
  $("evals").innerHTML = runs.length ? `
    <tr><th>種類</th><th>モデル</th><th class="num">結果</th><th></th><th>いつ</th></tr>` +
    runs.slice(0, 25).map(r => `<tr>
      <td>${esc(r.kind)}</td><td>${esc(r.model)}</td>
      <td class="num">${r.passed}/${r.total}</td>
      <td><span class="bar"><i style="width:${Math.round(r.rate*100)}%"></i></span>
          <span class="k"> ${Math.round(r.rate*100)}%</span></td>
      <td class="k">${esc(r.at)}</td></tr>`).join("")
    : `<tr><td class="empty">まだありません</td></tr>`;
}

function renderMemories(rows) {
  // **件数だけでは間違って覚えた事実に気づけない。** 中身と、1件ずつ消す口を出す。
  if (!rows.length) {
    $("memories").innerHTML = '<div class="empty">まだ何も覚えていません。</div>';
    return;
  }
  $("memories").innerHTML = rows.map((m) => `<div class="row">
    <div class="u">${esc(m.fact)}</div>
    <div class="meta">
      ${m.subject ? `<span class="tag">${esc(m.subject)}</span>` : ""}
      <span>${esc(m.created)}</span>
      <button onclick="forgetOne(${m.id})">消す</button>
    </div></div>`).join("");
}

async function forgetOne(id) {
  // **取り返しがつかないので確認する。** CLI の /forget が yes を求めるのと同じ。
  if (!confirm("この記憶を消します。取り消せません。")) return;
  await fetch("/api/forget", {method:"POST",
    headers:{"Content-Type":"application/json"}, body: JSON.stringify({id})});
  load();
}

async function resolve(index) {
  await fetch("/api/resolve", {method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({index})});
  load();
}

load();
setInterval(load, 15000);
</script></body></html>
"""


COMPARE_PAGE: Final[str] = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>版くらべ</title>
<style>
:root{--bg:#fbfbfa;--fg:#1c1c1a;--dim:#6b6b66;--line:#e3e3df;--bad:#b4441f;--ok:#3d6b4a;--card:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#161614;--fg:#e8e6e1;--dim:#96938c;--line:#2e2c28;--bad:#e08a63;--ok:#8fbf9f;--card:#1e1c19}}
*{box-sizing:border-box}
body{margin:0;padding:24px;background:var(--bg);color:var(--fg);
 font:15px/1.7 -apple-system,"Hiragino Kaku Gothic ProN","Yu Gothic UI",sans-serif}
h1{font-size:19px;margin:0 0 4px}
h2{font-size:14px;margin:26px 0 10px;color:var(--dim);font-weight:600;letter-spacing:.04em}
a{color:inherit}
.sub{color:var(--dim);font-size:13px;margin-bottom:18px}
textarea{width:100%;min-height:62px;font:inherit;padding:10px 12px;border:1px solid var(--line);
 border-radius:10px;background:var(--card);color:var(--fg);resize:vertical}
input[type=text]{width:100%;font:inherit;padding:8px 12px;border:1px solid var(--line);
 border-radius:10px;background:var(--card);color:var(--fg)}
button{font:inherit;font-size:13px;padding:6px 16px;border:1px solid var(--line);
 border-radius:99px;background:transparent;color:var(--fg);cursor:pointer}
button:hover{border-color:var(--fg)}
button:disabled{opacity:.45;cursor:default}
button.primary{border-color:var(--fg)}
.models{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
.models label{border:1px solid var(--line);border-radius:99px;padding:3px 12px;
 font-size:12px;cursor:pointer}
.models input{margin-right:6px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
 padding:12px 14px;margin-bottom:8px}
.card.tool{border-left:3px solid var(--ok)}
.card.write{border-left:3px solid var(--bad)}
.name{font-weight:600;font-size:13px}
.tool{font-size:12px;color:var(--dim);margin-top:3px;font-family:ui-monospace,Consolas,monospace}
.body{margin-top:6px;white-space:pre-wrap}
.meta{font-size:11px;color:var(--dim);margin-top:6px}
.empty{color:var(--dim);font-size:14px;padding:12px 0}
.row{display:flex;gap:8px;align-items:center;margin-top:10px;flex-wrap:wrap}
</style></head><body>
<h1>版くらべ</h1>
<div class="sub">
同じ発話を複数の版にぶつけて並べる。<b>書き込み系の道具は実行しない</b>
(set_timer / remember_fact / cancel_timer は呼ぼうとした引数だけ見せる)。
&nbsp;<a href="/">&larr; ダッシュボード</a>
</div>

<textarea id="u" placeholder="ここに発話を書く&#10;例: 何分待たされたと思ってるんだ"></textarea>
<div class="models" id="models"></div>
<div class="row">
  <button class="primary" id="run">くらべる</button>
  <span id="status" class="meta"></span>
</div>

<h2>結果</h2>
<div id="out"><div class="empty">まだ何も試していません。</div></div>

<div id="verdict" style="display:none">
  <h2>どれが正しい</h2>
  <div class="models" id="picks"></div>
  <input type="text" id="note" placeholder="理由(任意)。例: 予約依頼なのにタイマーが立つ">
  <div class="row"><button id="save">記録する</button><span id="saved" class="meta"></span></div>
</div>

<script>
let LAST = null;
const $ = (id) => document.getElementById(id);

async function loadModels() {
  const names = await (await fetch("/api/models")).json();
  if (!names.length) {
    $("models").innerHTML = '<span class="empty">版が見つかりません</span>'; return;
  }
  const pref = (n) => n.startsWith("jarvis-v18") || n.startsWith("jarvis-v11");
  $("models").innerHTML = names.map((n) =>
    `<label><input type="checkbox" value="${n}" ${pref(n) ? "checked" : ""}>${n}</label>`).join("");
}

function picked() {
  return [...document.querySelectorAll("#models input:checked")].map((e) => e.value);
}

function render(results) {
  $("out").innerHTML = results.map((r) => {
    const write = r.tool && !r.executed;
    const cls = r.tool ? (write ? "card write" : "card tool") : "card";
    const args = Object.keys(r.arguments || {}).length
      ? " " + JSON.stringify(r.arguments) : "";
    const tool = r.tool
      ? `${r.tool}${args}${write ? "  ← 実行せず(書き込み系)" : ""}` : "道具なし";
    return `<div class="${cls}">
      <div class="name">${r.model}</div>
      <div class="tool">${tool}</div>
      <div class="body">${(r.content || r.error || "").replace(/</g, "&lt;")}</div>
      <div class="meta">prefill ${Math.round(r.prefill_ms)}ms / decode ${Math.round(r.decode_ms)}ms
        / 合計 ${Math.round(r.wall_ms)}ms</div>
    </div>`;
  }).join("");
  $("picks").innerHTML = results.map((r) =>
    `<label><input type="radio" name="v" value="${r.model}">${r.model}</label>`).join("")
    + '<label><input type="radio" name="v" value="どれも違う">どれも違う</label>';
  $("verdict").style.display = "";
  $("saved").textContent = "";
}

$("run").onclick = async () => {
  const utterance = $("u").value.trim();
  const models = picked();
  if (!utterance || !models.length) { $("status").textContent = "発話と版を選ぶこと"; return; }
  $("run").disabled = true;
  $("status").textContent = models.length + " 版に順に投げています…";
  try {
    const res = await fetch("/api/compare", {method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({utterance, models})});
    const data = await res.json();
    if (data.error) { $("status").textContent = data.error; return; }
    LAST = {utterance, results: data.results};
    render(data.results);
    $("status").textContent = "";
  } finally { $("run").disabled = false; }
};

$("save").onclick = async () => {
  if (!LAST) return;
  const sel = document.querySelector("#picks input:checked");
  await fetch("/api/verdict", {method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({utterance: LAST.utterance, results: LAST.results,
      verdict: sel ? sel.value : "", note: $("note").value})});
  $("saved").textContent = "logs/versus.jsonl に記録しました";
  $("note").value = "";
};

$("u").addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") $("run").click();
});

loadModels();
</script></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--journal", default="", help="記録の場所(既定は logs/journal.jsonl)")
    parser.add_argument("--memory-db", default="", help="記憶の場所(既定は data/memory/facts.db)")
    parser.add_argument("--timers", default="", help="タイマーの場所(既定は data/timers.json)")
    parser.add_argument("--no-open", action="store_true", help="ブラウザを開かない")
    args = parser.parse_args(argv)

    journal.set_path(args.journal or journal.DEFAULT_PATH)
    memory.set_db_path(args.memory_db or memory.DEFAULT_DB_PATH)
    # **覗くだけ。** `set_notifier` も `start()` も呼ばない。
    # ダッシュボードでタイマーを鳴らしたら、CLI と二重に鳴る。
    timers.set_store_path(args.timers or timers.DEFAULT_STORE_PATH)

    url = f"http://{HOST}:{args.port}/"
    server = HTTPServer((HOST, args.port), Handler)
    print(f"{url} で開いています。Ctrl+C で終了。")
    print("**この端末からしか見えません**(127.0.0.1 のみ)。")
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n終了します")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
