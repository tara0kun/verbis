"""手元のダッシュボードのテスト。

集めた失敗は**見て直さないと的にならない**ので、その「見る」側。

守りたいのは 3 つ。

1. **外に出さない。** 中身は生活の生ログ。127.0.0.1 にだけ bind する
2. **自己完結。** 外部の CDN を読むと、開いた事実が外に漏れる
3. **対応済みにしても発話は消さない。** 学習の材料なので残す
"""

from __future__ import annotations

import ast
import json
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import HTTPServer

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import journal, memory, web  # noqa: E402

PORT = 8791


@pytest.fixture()
def server(tmp_path: pathlib.Path):
    """実データに触らないサーバを立てる。"""
    journal.set_path(tmp_path / "j.jsonl")
    memory.set_db_path(tmp_path / "m.db")
    httpd = HTTPServer((web.HOST, PORT), web.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.2)
    yield f"http://{web.HOST}:{PORT}"
    httpd.shutdown()
    httpd.server_close()
    journal.set_path(None)
    memory.set_db_path(":memory:")


#: 応答を待つ秒数。**5 秒では負荷中に誤報が出た。**
#: 2026-10-21 に 2 回踏んだ: 17 GB のダウンロード中と、別環境での
#: 学習中。どちらも `test_評価の履歴を読める` が TimeoutError で落ち、
#: 単独で回すと通った。**試験が機械の忙しさで結果を変えるなら、
#: 落ちたときに本物の不具合かどうかを判断できない。**
#: ここは「応答が返るか」を見る試験で、速さを測る試験ではないので
#: 余裕を取る。遅さを測りたいなら別の試験を立てる。
WAIT_SECONDS: float = 30.0


def get(base: str, path: str):
    return json.loads(
        urllib.request.urlopen(base + path, timeout=WAIT_SECONDS).read())


def post(base: str, path: str, payload: dict):
    request = urllib.request.Request(
        base + path, method="POST",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(request, timeout=WAIT_SECONDS).read())


# --------------------------------------------------------------------------
# 外に出さない
# --------------------------------------------------------------------------

def test_ローカルにしかbindしない() -> None:
    """`0.0.0.0` にすると同じ LAN の誰でも生活ログを読める。

    文字列で探すと**なぜ使わないかを説明したコメント**に引っかかるので、
    構文木で「実際に書かれている文字列リテラル」だけを見る。
    """
    assert web.HOST == "127.0.0.1"
    tree = ast.parse((REPO / "jarvis" / "web.py").read_text(encoding="utf-8"))
    literals = {
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        and len(node.value) < 40          # docstring は除く
    }
    assert "0.0.0.0" not in literals


def test_ページが自己完結している(server: str) -> None:
    """外部の CDN を読むと、開いた事実がその相手に伝わる。"""
    html = urllib.request.urlopen(server + "/", timeout=WAIT_SECONDS).read().decode("utf-8")
    for mark in ("cdn", "googleapis", "unpkg", "jsdelivr", "https://"):
        assert mark not in html.lower(), mark
    assert "<script>" in html and "<style>" in html


def test_アクセスログを残さない() -> None:
    """何を見たかも生活の情報。残さない。"""
    import inspect

    source = inspect.getsource(web.Handler.log_message)
    assert "pass" in source


def test_埋め込みを禁じている(server: str) -> None:
    response = urllib.request.urlopen(server + "/", timeout=WAIT_SECONDS)
    assert response.headers.get("X-Frame-Options") == "DENY"


# --------------------------------------------------------------------------
# 中身
# --------------------------------------------------------------------------

def test_状態を返す(server: str) -> None:
    memory.remember("燃えるゴミは火曜と金曜", "ゴミの日")
    state = get(server, "/api/state")
    assert state["memory"] == 1
    assert state["journal"]["total"] == 0


def test_失敗した会話を返す(server: str) -> None:
    journal.record("札幌の天気", "取れませんでした",
                   ["get_weather"], ["取得できなかった"])
    rows = get(server, "/api/journal")
    assert len(rows) == 1
    assert rows[0]["failed"] is True
    assert rows[0]["reason"] == "tool_error"


def test_評価の履歴を読める(server: str) -> None:
    """すでに溜まっている CSV から成績を拾う。"""
    if not list((REPO / "eval" / "results").glob("*.csv")):
        pytest.skip("計測結果の CSV は公開版に含まれない")
    payload = get(server, "/api/evals")
    assert payload["evals"], "評価の履歴が読めていない"
    first = payload["evals"][0]
    assert 0 <= first["rate"] <= 1
    assert first["passed"] <= first["total"]


# --------------------------------------------------------------------------
# 対応済みにする
# --------------------------------------------------------------------------

def test_対応済みにすると一覧から消える(server: str) -> None:
    journal.record("札幌の天気", "取れませんでした",
                   ["get_weather"], ["取得できなかった"])
    assert get(server, "/api/state")["journal"]["failed"] == 1
    assert post(server, "/api/resolve", {"index": 0})["ok"] is True
    assert get(server, "/api/state")["journal"]["failed"] == 0


def test_対応済みにしても発話は消さない(server: str) -> None:
    """**学習の材料なので残す。** 消すと集めた意味が無くなる。"""
    journal.record("札幌の天気", "取れませんでした",
                   ["get_weather"], ["取得できなかった"])
    post(server, "/api/resolve", {"index": 0})
    rows = get(server, "/api/journal")
    assert len(rows) == 1
    assert rows[0]["user"] == "札幌の天気"
    assert "対応済み" in rows[0]["note"]


@pytest.mark.parametrize("payload", [{"index": 99}, {"index": -1}, {}, {"index": "あ"}])
def test_壊れた要求を弾く(server: str, payload: dict) -> None:
    with pytest.raises(urllib.error.HTTPError) as caught:
        post(server, "/api/resolve", payload)
    assert caught.value.code == 400


def test_知らない道は404(server: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(server + "/api/nope", timeout=WAIT_SECONDS)
    assert caught.value.code == 404


# === この端末の外からの POST を断る (2026-10-30) =======================
#   2026-10-29 のコードレビューで実測された: web.py / api.py は Origin を
#   検査せず、**外部サイトからの POST で記憶が消える**(`/api/forget`)。
#   bind が localhost でも、**利用者が開いているページの JavaScript は
#   その人のブラウザから localhost を叩ける。**

class _Headers:
    """`self.headers` の代わり。`get` だけ使う。"""

    def __init__(self, **kw) -> None:
        self._kw = {k.replace("_", "-"): v for k, v in kw.items()}

    def get(self, key, default=None):
        return self._kw.get(key, default)


def test_同じ端末からの要求は通ること() -> None:
    """**締めすぎないこと。** 通常のブラウザと curl が通らなければ使えない。"""
    for headers in (
        _Headers(Host="localhost:8765", Origin="http://localhost:8765"),
        _Headers(Host="127.0.0.1:8765", Origin="http://127.0.0.1:8765"),
        _Headers(Host="[::1]:8765"),
        _Headers(Host="localhost:8765"),              # curl は Origin を送らない
        _Headers(Host="localhost:8765", Origin="null"),
    ):
        assert web.local_only(headers) is None, headers._kw


def test_外のサイトからの要求を断ること() -> None:
    """**Origin が別サイトなら断る。** ブラウザが付けるので偽装できない。"""
    got = web.local_only(_Headers(Host="localhost:8765",
                                  Origin="https://evil.example"))
    assert got is not None and "Origin" in got, got


def test_前方一致で騙されないこと() -> None:
    """`localhost.evil.example` を localhost と見なさないこと。"""
    got = web.local_only(_Headers(Host="localhost:8765",
                                  Origin="http://localhost.evil.example"))
    assert got is not None, got


def test_DNS再束縛を断ること() -> None:
    """**Host を見る理由。** 攻撃者のドメインが 127.0.0.1 を指していても、
    ブラウザが送る Host はそのドメイン名になる。"""
    got = web.local_only(_Headers(Host="evil.example:8765"))
    assert got is not None and "Host" in got, got


def test_Host_が無ければ断ること() -> None:
    assert web.local_only(_Headers()) is not None


def test_外のサイトからのPOSTは403で断られること(server: str) -> None:
    """**HTTP の口でも効いていること。** 単体で効いても配線漏れがある。"""
    request = urllib.request.Request(
        server + "/api/forget", method="POST",
        data=json.dumps({"index": 0}).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Origin": "https://evil.example"},
    )
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(request, timeout=WAIT_SECONDS)
    assert caught.value.code == 403, caught.value.code


def test_同じ検査を二度書いていないこと() -> None:
    """**出どころを 1 つにする。** api.py は web.py の関数を使うこと。

    同じ検査を 2 か所に書けば必ずずれる(レビュー §4 と同じ型の指摘)。
    """
    api_src = (pathlib.Path(__file__).resolve().parent.parent
               / "jarvis" / "api.py").read_text(encoding="utf-8")
    assert "from jarvis.web import local_only" in api_src
    assert "def local_only" not in api_src, "api.py が自前で持っている"


def test_外のサイトからのGETは403で断られること(server: str) -> None:
    """**読む口でも効いていること。**(2026-10-30)

    守りは POST にしか掛かっていなかった。`/api/memories` は**記憶の中身**を
    そのまま返すので、ここが開いていると外のページから読める。
    """
    request = urllib.request.Request(
        server + "/api/memories",
        headers={"Origin": "https://evil.example"})
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(request, timeout=WAIT_SECONDS)
    assert caught.value.code == 403, caught.value.code


def test_DNS再束縛でGETの応答を読めないこと(server: str) -> None:
    """**Host を見る理由は読み取りにも効く。**

    攻撃者のドメインが 127.0.0.1 を指せば、そのページから見てここは
    **同一オリジン**になる。つまり Origin は自サイトのものになり、
    **応答が読める。** 止められるのは Host だけ。
    """
    request = urllib.request.Request(
        server + "/api/journal",
        headers={"Host": "evil.example:8765"})
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(request, timeout=WAIT_SECONDS)
    assert caught.value.code == 403, caught.value.code


def test_読む口と書く口の両方で検査を呼んでいること() -> None:
    """**配線漏れを機械で捕まえる。**

    今日 1 日で同じ型の欠陥を何度も踏んだ: **検査は在るのに呼ばれていない。**
    レビューは POST しか挙げていなかったので、挙がった分だけ直して
    「指摘は直った」と読むと穴が半分残る。**口が増えたときに落ちる試験**に
    しておく。
    """
    import inspect

    from jarvis import api as api_mod

    for where, handler in (("web", web.Handler), ("api", api_mod.Handler)):
        for name in ("do_GET", "do_POST"):
            body = inspect.getsource(getattr(handler, name))
            assert "local_only(self.headers)" in body, f"{where}.{name}"
