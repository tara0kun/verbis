"""記憶が再起動をまたいで残るかのテスト。

`remember_fact` はプロセス内のリストで、「覚えといて」と頼まれたことを
**再起動で全部忘れていた**。記憶層としては成立していない。

このテストが守るのは 2 つ。

1. **本当に残ること。** 別の接続から読めることまで確かめる
2. **評価が実データを消さないこと。** ハーネスはケース間で `reset_memory()` を
   呼ぶ。永続化した記憶を指したまま評価を流したら本人の記憶が全部消える。
   取り返しがつかないので、事故では起きないことを機械で保証する
"""

from __future__ import annotations

import ast
import pathlib
import sqlite3
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import memory, tools  # noqa: E402


@pytest.fixture(autouse=True)
def _volatile() -> None:
    """既定の揮発状態に戻してから始める。実データには絶対に触らない。"""
    memory.set_db_path(":memory:")
    yield
    memory.set_db_path(":memory:")


# --------------------------------------------------------------------------
# 保存と想起
# --------------------------------------------------------------------------

def test_保存したものを引ける() -> None:
    tools.remember_fact("燃えるゴミは火曜と金曜", "ゴミの日")
    assert "火曜と金曜" in tools.recall_fact("ゴミ")


def test_同じ内容を二度言われても重複しない() -> None:
    """同じことは何度も言われる。52行に増えても意味が無い。"""
    for _ in range(3):
        tools.remember_fact("燃えるゴミは火曜と金曜", "ゴミの日")
    assert memory.count() == 1


def test_主題が違えば別の記憶として扱う() -> None:
    memory.remember("11月", "ボイラーの点検")
    memory.remember("11月", "灯油の配達")
    assert memory.count() == 2


def test_無い記憶は正直に言う() -> None:
    assert "見つからなかった" in tools.recall_fact("誰も言っていない話")


def test_空の検索語を拒む() -> None:
    assert "空" in tools.recall_fact("")


# --------------------------------------------------------------------------
# 永続化。ここがスタブだった部分。
# --------------------------------------------------------------------------

def test_再起動しても残る(tmp_path: pathlib.Path) -> None:
    """接続を閉じて開き直しても読めることを確かめる。

    プロセス再起動の代わりに接続を張り直す。ファイルに書けていなければ
    ここで消える。
    """
    db = tmp_path / "facts.db"
    memory.set_db_path(db)
    tools.remember_fact("父の誕生日は3月12日", "父の誕生日")
    memory.close()

    memory.set_db_path(db)          # 開き直す
    assert memory.count() == 1
    assert "3月12日" in tools.recall_fact("父の誕生日")


def test_保存先を作っていなくても書ける(tmp_path: pathlib.Path) -> None:
    """初回起動時に data/memory/ が無くても落ちないこと。"""
    db = tmp_path / "まだ無い" / "深い" / "facts.db"
    memory.set_db_path(db)
    memory.remember("テスト")
    assert db.is_file()


def test_WALで開いている(tmp_path: pathlib.Path) -> None:
    """読み書きが同時に来ても待たせないため。音声対話では体感に出る。"""
    db = tmp_path / "facts.db"
    memory.set_db_path(db)
    memory.remember("何か")
    with sqlite3.connect(db) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"


def test_1件だけ消せる() -> None:
    first = memory.remember("消される話")
    memory.remember("残る話")
    assert memory.forget(first.id) is True
    assert memory.count() == 1
    assert memory.forget(first.id) is False


# --------------------------------------------------------------------------
# 事故の防止。ここが本題。
# --------------------------------------------------------------------------

def test_永続化した記憶はforceなしで消せない(tmp_path: pathlib.Path) -> None:
    """評価ハーネスはケース間で reset_memory() を呼ぶ。

    永続化した記憶を指したまま評価を流したら、本人の記憶が全部消える。
    取り返しがつかない操作なので、事故では起きないようにしてある。
    """
    memory.set_db_path(tmp_path / "facts.db")
    memory.remember("消えてはいけない話")

    with pytest.raises(RuntimeError, match="永続化"):
        memory.clear()
    assert memory.count() == 1

    with pytest.raises(RuntimeError):
        tools.reset_memory()
    assert memory.count() == 1

    memory.clear(force=True)        # 明示すれば消せる
    assert memory.count() == 0


def test_揮発ならreset_memoryで消える() -> None:
    """評価はこちらの経路を通る。ケース間の持ち越しを断つため。"""
    tools.remember_fact("一時的な話")
    assert memory.count() == 1
    tools.reset_memory()
    assert memory.count() == 0


def test_既定は揮発() -> None:
    """既定がファイルだったら、評価を1回流すだけで本人の記憶が消える。"""
    import importlib

    fresh = importlib.reload(memory)
    assert fresh.get_db_path() == ":memory:"
    assert fresh.is_persistent() is False


@pytest.mark.parametrize("module", ["eval.harness", "eval.probe"])
def test_評価系は明示的に揮発させている(module: str) -> None:
    """既定に頼らない。既定が変わった瞬間に黙って壊れるため。"""
    name = module.split(".")[-1]
    source = (REPO / "eval" / f"{name}.py").read_text(encoding="utf-8")
    assert 'memory.set_db_path(":memory:")' in source, f"{name} が記憶を固定していない"


def test_保存先をメッセージに出さない(tmp_path: pathlib.Path) -> None:
    """中身は生活の生ログ。パスを出すとスタックトレースを貼った瞬間に漏れる。"""
    memory.set_db_path(tmp_path / "秘密の場所" / "facts.db")
    memory.remember("何か")
    try:
        memory.clear()
    except RuntimeError as exc:
        assert "秘密の場所" not in str(exc)
        assert str(tmp_path) not in str(exc)
    else:
        pytest.fail("例外が出ていない")


def test_秘密情報は保存しない() -> None:
    """既存の防御が SQLite 化で外れていないことを確かめる。"""
    result = tools.remember_fact("Amazonのパスワードは abc123", "Amazon")
    assert "秘密情報" in result
    assert memory.count() == 0


# --------------------------------------------------------------------------
# CLI が長期記憶を消さないこと
#
# 通しで動かして見つけた実バグ。**永続化を有効にすると CLI が起動できなかった。**
#   File "jarvis/cli.py", line 367, in main
#       reset_memory()
#   RuntimeError: 永続化された記憶を消そうとした。
#
# reset_memory() は評価ハーネスがケース間で呼ぶための関数で、CLI が呼ぶと
# 起動のたびに覚えたことが消える。ユニットテストでは掴めなかった。
# --------------------------------------------------------------------------

def test_CLIは長期記憶を消す関数を呼ばない() -> None:
    """起動のたびに覚えたことが消えるのを防ぐ番人。

    構文木で「呼び出し」だけを見る。文字列で探すと、なぜ呼ばないのかを
    説明したコメントにも引っかかってしまう(実際に引っかかった)。
    """
    source = (REPO / "jarvis" / "cli.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "reset_memory" not in called, (
        "cli.py が reset_memory() を呼んでいる。"
        "これは評価ハーネス用の関数で、呼ぶと長期記憶が消える。"
    )


def test_resetは記憶を残すと明示している() -> None:
    """`/reset` は会話履歴を消す命令であって、覚えたことを消す命令ではない。

    黙って消すのはユーザーが頼んでいない破壊的な操作にあたる。
    """
    source = (REPO / "jarvis" / "cli.py").read_text(encoding="utf-8")
    assert "覚えたことは残ります" in source


def test_忘れる操作は確認を要求する() -> None:
    """取り返しがつかないので、件数を見せたうえで明示的な確認を取る。"""
    source = (REPO / "jarvis" / "cli.py").read_text(encoding="utf-8")
    assert "/forget yes" in source
    assert "clear(force=True)" in source
