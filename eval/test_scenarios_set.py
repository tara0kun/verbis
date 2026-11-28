"""場面集そのものの整合性を確かめる(モデルは動かさない)。

`eval/scenarios.py` は実モデルが要るので通常のテストでは回せない。
ここでは**設問の側が壊れていないか**だけを見る。

設問が壊れる例は実際に踏んだ。初版の s007 は
「駐輪場の暗証番号は5108。覚えといて」で書いたが、
`looks_like_secret` が正しく保存を拒否して落ちた。**設問のほうが誤りだった** —
秘密情報を覚えさせないのは意図した安全機構である。
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis.tools import looks_like_secret  # noqa: E402

SET = REPO / "eval" / "scenarios.jsonl"
ROWS = [
    json.loads(line)
    for line in SET.read_text(encoding="utf-8").splitlines()
    if line.strip()
]


def test_場面がある() -> None:
    assert len(ROWS) >= 10


def test_idが重複していない() -> None:
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_各ターンに期待がある(row: dict) -> None:
    """状態の期待が無いターンがあると、そこは何も検査していない。"""
    for turn in row["turns"]:
        assert "user" in turn
        assert any(k in turn for k in ("timers", "memory", "must_include")), (
            f"{row['id']} のターン「{turn['user']}」に期待が無い"
        )


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_覚えさせる発話が秘密情報でない(row: dict) -> None:
    """**初版の s007 でこれを踏んだ。**

    `looks_like_secret` が拒否するものを覚えさせようとすると、
    安全機構が正しく働いているのに設問が落ちる。
    """
    for turn in row["turns"]:
        if turn.get("memory", 0) > 0:
            assert not looks_like_secret(turn["user"]), (
                f"{row['id']}「{turn['user']}」は保存を拒否される"
            )


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_なぜその場面かが書いてある(row: dict) -> None:
    """**note が無い設問は、後から読んで何を守っているか分からない。**"""
    assert len(row.get("note", "")) >= 20, row["id"]


def test_複数を扱う場面が含まれている() -> None:
    """**この場面集が存在する理由がここにある。**

    既存の物差し(golden / tool_probe / capability_probe / empty_probe)は
    すべて単ターンで、複数のタイマーや複数件の記憶を扱う場面が 1 つも無い。
    実害 4 件はどれもその穴に隠れていた。
    """
    multi_timer = [r for r in ROWS if any(t.get("timers", 0) >= 2 for t in r["turns"])]
    multi_memory = [r for r in ROWS if any(t.get("memory", 0) >= 2 for t in r["turns"])]
    assert multi_timer, "タイマーを複数扱う場面が無い"
    assert multi_memory, "記憶を複数扱う場面が無い"


# --------------------------------------------------------------------------
# F-2: 場面集の履歴の積み方が本番と違い、user 発話が二重に入っていた
# --------------------------------------------------------------------------

def test_場面集が履歴にuserを二重に積まないこと():
    """**レビュー F-2（2026-10-29・重要度 高）。**

    `chat_with_tools` が返す `messages` には**渡した user が既に入っている**
    （`client.py` の `"messages": history`）。`messages` で置き換えたあとに
    user を積むと**二重になる**。

    積み上がる履歴が
    `[..., user, assistant(tool_calls), tool, user(重複), assistant]`
    になり、**本番と違う形で測っていた。** 「モデルのせいに見えるが原因は
    ハーネス」の型で、どちら向きにも数字を動かしうる。
    """
    src = (REPO / "eval" / "scenarios.py").read_text(encoding="utf-8")
    body = src.split("def run_scenario")[1]
    assert 'history.append({"role": "user"' not in body, (
        "`messages` で置き換えたあとに user を積んでいる（二重になる）。"
        "user は `[*history, {...}]` で渡しているので積む必要がない")


def test_本番は先にuserを積んでから置き換えること():
    """**場面集が真似ている相手の形を固定する。**

    本番(`cli.run_turn`)は
    `history.append(user)` → `history[:] = resp["messages"]` の順。
    こちらが変わると場面集の「積まない」が正しくなくなるので、
    **両方を同じ試験で縛る。**
    """
    src = (REPO / "jarvis" / "cli.py").read_text(encoding="utf-8")
    body = src.split("def run_turn")[1]
    at_user = body.find('history.append({"role": "user"')
    at_swap = body.find('history[:] = list(resp.get("messages")')
    assert at_user >= 0, "本番が user を積んでいない"
    assert at_swap >= 0, "本番が messages で置き換えていない"
    assert at_user < at_swap, "本番の順序が変わった（場面集の前提が崩れる）"


# === docstring の検査を外した記録（2026-10-31）=============================
#   「docstring が『run_turn を通す』と書いているのに呼んでいない」を
#   **部分一致**で見る試験を置いた。だが直した docstring は
#   **元の誤りを引用している**（「元は『run_turn を通す』と書いていたが
#   通していなかった」）ので、**引用を主張と読んで鳴った。**
#
#   これはレビューが別の層(公開版では省いた)について指摘したのと同じ型
#   （**部分一致で中身を見ていない**）。今夜ずっと潰してきた誤報を
#   自分で作ることになるので外した。
#
#   docstring の正しさは上の 2 件が実質的に守っている
#   （user を二重に積まない / 本番の順序が変わっていない）。
#   **戻すなら、引用と主張を区別できる形で。**
