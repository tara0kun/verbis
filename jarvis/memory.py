"""覚えたことを再起動をまたいで保つ。

なぜ要るのか
------------
`remember_fact` はプロセス内のリストだった。
「覚えといて」と頼まれたことを**再起動で全部忘れる**ので、
記憶層としては成立していない。タイマーが鳴らなかったのと同じ種類の穴である。

既定は揮発。永続はCLIが選ぶ
---------------------------
**既定はメモリ上(`:memory:`)にしてある。** ファイルに書くのは
対話 CLI が起動時に明示的に選んだときだけ。`LIVE_SEARCH` と同じ考え方で、
理由は 2 つある。

1. **評価ハーネスが実データを壊さないため。** ハーネスはケース間で
   `reset_memory()` を呼ぶ。既定がファイルだったら、評価を 1 回流すだけで
   本人の記憶が全部消える。これは取り返しがつかない
2. **評価の決定性のため。** 前回の実行が残っていると、
   `recall_fact` の結果が実行順と履歴に依存する

privacy
-------
中身は生活の生ログそのもの(個人の予定や機微な情報を含む)。
`.gitignore` で `*.db` と `data/memory/` を除外してあるが、
**この module は保存先をログにも例外メッセージにも出さない**。
パスを出すと、スタックトレースを貼った瞬間に置き場所が漏れる。
"""

from __future__ import annotations

import pathlib
import sqlite3
import threading
from dataclasses import dataclass
from typing import Final

__all__ = [
    "Fact",
    "DEFAULT_DB_PATH",
    "clear",
    "close",
    "count",
    "forget",
    "get_db_path",
    "remember",
    "search",
    "summary",
    "set_db_path",
]

#: 対話 CLI が使う保存先。**既定ではここを使わない**(上の説明を参照)。
DEFAULT_DB_PATH: Final[pathlib.Path] = (
    pathlib.Path(__file__).resolve().parent.parent / "data" / "memory" / "facts.db"
)

_IN_MEMORY: Final[str] = ":memory:"

_lock = threading.RLock()
_path: str = _IN_MEMORY
_conn: sqlite3.Connection | None = None

_SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS facts (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    fact    TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT '',
    created TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts(subject);
"""


@dataclass(frozen=True)
class Fact:
    id: int
    fact: str
    subject: str
    created: str


def _connect() -> sqlite3.Connection:
    global _conn
    if _conn is not None:
        return _conn

    if _path != _IN_MEMORY:
        pathlib.Path(_path).parent.mkdir(parents=True, exist_ok=True)

    # check_same_thread=False にしているのは、タイマーの見張りスレッドや
    # 音声の再生スレッドから触りうるため。書き込みは _lock で直列化している。
    conn = sqlite3.connect(_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    if _path != _IN_MEMORY:
        # WAL にするのは、読み書きが同時に来ても待たせないため。
        # 音声対話で「記憶を引く」と「記憶する」が重なると体感に出る。
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(_SCHEMA)
    conn.commit()
    _conn = conn
    return conn


def set_db_path(path: str | pathlib.Path) -> None:
    """保存先を切り替える。`":memory:"` を渡すと揮発する。

    既に開いている接続は閉じる。切り替え後は次の操作で開き直す。
    """
    global _path, _conn
    with _lock:
        close()
        _path = _IN_MEMORY if str(path) == _IN_MEMORY else str(pathlib.Path(path))


def get_db_path() -> str:
    return _path


def is_persistent() -> bool:
    return _path != _IN_MEMORY


def close() -> None:
    global _conn
    with _lock:
        if _conn is not None:
            _conn.close()
            _conn = None


def remember(fact: str, subject: str = "") -> Fact:
    """事実を1件保存する。同じ内容が既にあれば上書きせず新しい行は作らない。

    重複を作らないのは、同じことを何度も言われる前提だから。
    「燃えるゴミは火曜と金曜」を毎週言われて 52 行になっても意味が無い。
    """
    text, topic = fact.strip(), subject.strip()
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT * FROM facts WHERE fact = ? AND subject = ?", (text, topic)
        ).fetchone()
        if row is None:
            cursor = conn.execute(
                "INSERT INTO facts (fact, subject) VALUES (?, ?)", (text, topic)
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM facts WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
        return Fact(row["id"], row["fact"], row["subject"], row["created"])


def all_facts() -> list[Fact]:
    """保存されている全件を新しい順に返す。照合は呼び出し側で行う。

    絞り込みを SQL でやらないのは、`jarvis.tools` 側が助詞を落とした
    bigram の重なりで測っているため。SQL の LIKE では同じ判定にならず、
    2 つの照合規則を持つと結果が食い違う。
    """
    with _lock:
        rows = _connect().execute("SELECT * FROM facts ORDER BY id DESC").fetchall()
    return [Fact(r["id"], r["fact"], r["subject"], r["created"]) for r in rows]


def summary(limit: int = 3) -> str:
    """覚えている事柄を、読み上げ向けの一文にする。

    なぜ要るか
    ----------
    `recall_fact` は検索語を要求するので、「何を覚えてる?」のような
    **一覧の問い**に答える手段が無かった。実測でモデルは語を発明して空振りする:

        「何を覚えてる?」 -> recall_fact(query='好み')
                          -> 「好みについての記憶は見つからなかった」

    **3 件保存されているのに『覚えていません』と答えていた。**
    利用者は保存に失敗したと受け取る。`timers.summary()` と同じ形で塞ぐ。

    Args:
        limit: 何件まで読み上げるか。音声なので全部は読まない。

    Returns:
        読み上げられる一文。何も無ければその旨。
    """
    facts = all_facts()
    if not facts:
        return "まだ何も覚えていません"

    shown = [f.fact for f in facts[:limit]]
    text = "、".join(shown)
    if len(facts) > limit:
        text += f"、ほか{len(facts) - limit}件"
    return f"{text}を覚えています"

def search(needle: str) -> list[Fact]:
    """部分一致で引く。`jarvis.tools` の類似度照合を補う粗い検索。"""
    key = f"%{needle.strip()}%"
    with _lock:
        rows = _connect().execute(
            "SELECT * FROM facts WHERE fact LIKE ? OR subject LIKE ? ORDER BY id DESC",
            (key, key),
        ).fetchall()
    return [Fact(r["id"], r["fact"], r["subject"], r["created"]) for r in rows]


def forget(fact_id: int) -> bool:
    """1件だけ消す。消せたら True。"""
    with _lock:
        conn = _connect()
        changed = conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,)).rowcount
        conn.commit()
    return bool(changed)


def count() -> int:
    with _lock:
        return int(_connect().execute("SELECT COUNT(*) AS n FROM facts").fetchone()["n"])


def clear(*, force: bool = False) -> None:
    """全件消す。

    **永続化しているときは `force=True` を要求する。**
    評価ハーネスはケース間で `reset_memory()` を呼ぶので、
    うっかり実データを指したまま評価を流したら本人の記憶が全部消える。
    取り返しがつかない操作なので、事故では起きないようにする。
    """
    with _lock:
        if is_persistent() and not force:
            raise RuntimeError(
                "永続化された記憶を消そうとした。"
                "評価や実験では set_db_path(':memory:') を使うこと。"
                "本当に消すなら clear(force=True)。"
            )
        conn = _connect()
        conn.execute("DELETE FROM facts")
        conn.commit()
