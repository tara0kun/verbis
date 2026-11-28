"""採取と変換のテスト。モデルは動かさない。

**採取は評価セットに触れてはいけない**、**同じ道は 1 本だけ**、
**難しい形を切り捨てない**の 3 つが要点。
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train"))
sys.path.insert(0, str(REPO / "trainbox" / "_tasks"))

import harvest  # noqa: E402
import make_harvested as mh  # noqa: E402
from tasks import TASKS  # noqa: E402


def _require_driver() -> None:
    """評価課題(sandbox/)が無い環境では skip する。公開版では省いている。"""
    if not (REPO / "sandbox" / "_tasks" / "driver.py").is_file():
        pytest.skip("評価課題(sandbox/)は公開版に含まれない")


def _row(task: str, turns: int, calls: list[tuple[str, dict]],
         flail: bool = False, truncated: bool = False) -> dict:
    messages: list[dict] = [
        {"role": "system", "content": "システム"},
        {"role": "user", "content": "頼む"},
    ]
    for name, args in calls:
        messages.append({"role": "assistant", "content": "",
                         "tool_calls": [{"function": {"name": name, "arguments": args}}]})
        messages.append({"role": "tool", "tool_name": name,
                         "content": "まだ完了にできません: x" if flail else "成功"})
    return {"task": task, "turns": turns, "truncated": truncated, "messages": messages}


# --------------------------------------------------------------------------
# 汚染を構造で防ぐ
# --------------------------------------------------------------------------

def test_学習用と評価用のディレクトリが違う():
    """**目視ではなく構造で防ぐ。** 同じ場所なら見比べるしかない。"""
    _require_driver()
    for spec in TASKS.values():
        assert spec["test"].startswith("trainbox/"), spec["test"]
    driver_tasks = (REPO / "sandbox" / "_tasks" / "driver.py").read_text(encoding="utf-8")
    assert "trainbox" not in driver_tasks, "評価側が学習用の場所を見ている"


def test_評価セットが守られている():
    """採取中に `sandbox/` を触ったら戻す仕掛けがあること。"""
    _require_driver()
    names = {p.relative_to(REPO).as_posix() for p in harvest._guarded_files()}
    assert any(n.startswith("sandbox/") for n in names)


def test_学習課題の発話が評価課題と重ならない():
    """**同じ頼み方を両方に置かない。** 覚えたかどうかを測ることになる。"""
    _require_driver()
    sys.path.insert(0, str(REPO / "sandbox" / "_tasks"))
    import driver
    from generate_data import _similar

    worst = 0.0
    pair = ("", "")
    for spec in TASKS.values():
        for ask in spec["asks"]:
            for other in driver.TASKS.values():
                score = _similar(ask, other["instruction"])
                if score > worst:
                    worst, pair = score, (ask, other["instruction"])
    assert worst < 0.60, f"{worst:.2f}: {pair[0][:40]} <- {pair[1][:40]}"


# --------------------------------------------------------------------------
# 選び方
# --------------------------------------------------------------------------

def test_同じ道は1本だけ():
    calls = [("read_file", {"path": "a.py"}), ("finish", {"summary": "済"})]
    rows = [_row("H1", 5, calls), _row("H1", 5, calls), _row("H1", 5, calls)]
    assert len(mh.pick(rows, per_task=4)) == 1


def test_課題ごとに上限がかかる():
    """易しい課題が採取を占めないこと。"""
    rows = [_row("H1", 5 + i, [("read_file", {"path": f"{i}.py"})]) for i in range(9)]
    assert len(mh.pick(rows, per_task=3)) == 3


def test_打ち切られた軌跡は採らない():
    rows = [_row("H1", 24, [("read_file", {"path": "a.py"})], truncated=True)]
    assert mh.pick(rows, per_task=4) == []


def test_空回りは捨てずに順位を下げる():
    """**一律に捨てると難しい形の手本がゼロになる。**

    実測(2026-09-08)で H7(改名)と H8(引数追加)は、素のモデルが
    押し返されて初めて直しており、成功例が全部「空回りあり」だった。
    """
    clean_row = _row("H7", 9, [("read_file", {"path": "a.py"})])
    dirty_row = _row("H7", 5, [("read_file", {"path": "b.py"})], flail=True)
    got = mh.pick([dirty_row, clean_row], per_task=2)
    assert len(got) == 2, "空回りを捨てている"
    # きれいなほうが先。短さより優先する。
    assert got[0] is clean_row


def test_空回りしかなくても採る():
    dirty = _row("H8", 22, [("read_file", {"path": "a.py"})], flail=True)
    assert len(mh.pick([dirty], per_task=4)) == 1


# --------------------------------------------------------------------------
# 学習形式への変換
# --------------------------------------------------------------------------

def test_systemを落とす():
    """**焼くときに profile が付ける。** 二重に入れない。"""
    got = mh.clean(_row("H1", 5, [("read_file", {"path": "a.py"})]))
    assert [m["role"] for m in got][:1] == ["user"]
    assert all(m["role"] != "system" for m in got)


def test_道具呼び出しの形が学習データと揃う():
    got = mh.clean(_row("H1", 5, [("read_file", {"path": "a.py"})]))
    assistant = next(m for m in got if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["function"]["name"] == "read_file"
    assert assistant["tool_calls"][0]["function"]["arguments"] == {"path": "a.py"}
    tool = next(m for m in got if m["role"] == "tool")
    assert tool["tool_name"] == "read_file"


@pytest.mark.parametrize("path", ["codetools_v8.jsonl"])
def test_採れたデータが読める(path: str):
    target = REPO / "train" / "data" / path
    if not target.is_file():
        pytest.skip("まだ作っていない")
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    real = [r for r in rows if r["category"] == "code_real"]
    assert real, "実際に通った軌跡が 1 本も入っていない"
    for row in real:
        assert row["messages"][0]["role"] == "user"
        names = [c["function"]["name"]
                 for m in row["messages"] for c in (m.get("tool_calls") or [])]
        assert names, "道具を 1 つも呼んでいない"


def test_課題の定義は検索から外れている():
    """**答えの鍵を測られる側に見せない。**

    2026-09-09 に実害が出た。H9 を解いていたエージェントが検索で
    `trainbox/_tasks/tasks.py` を見つけ、`"remove": ["roman.py"]` を
    `[]` に書き換えた。以降その課題は最初から正解が置いてある状態で回り、
    通って当たり前になった。除外は broken/ と fixed/ だけだった。
    """
    from jarvis import devtools

    joined = " ".join(devtools._FIND_EXCLUDES)
    assert "**/_tasks/**" in joined, "課題の定義が検索できてしまう"


def test_課題の定義も守られている():
    """書き換えられたら測定そのものが変わる。"""
    _require_driver()
    names = {p.relative_to(REPO).as_posix() for p in harvest._guarded_files()}
    assert "trainbox/_tasks/tasks.py" in names
    driver_src = (REPO / "sandbox" / "_tasks" / "driver.py").read_text(encoding="utf-8")
    assert "sealed" in driver_src, "評価側が課題の定義を控えていない"


def test_学習データは検索から外れている():
    """**採取の出力が採取の入力を汚染する。**

    2026-09-09 に実測。採れた軌跡を `train/data` に置いた直後、改名の課題が
    9/18 から 0/10 に落ちた。探した識別子が 67 件返り、その大半が
    採取済みの jsonl に入っていた**自分の過去の解答**だった。
    このリポジトリは同じ理由で `result_*.json` を既に外している。
    """
    from jarvis import devtools

    joined = " ".join(devtools._FIND_EXCLUDES)
    assert "**/train/data/**" in joined, "学習データが検索できてしまう"


def test_道具を呼ばない軌跡は採らない():
    """**「触らないのが正解」の課題では、何もしなくても判定が通る。**

    T5 で踏んだのと同じ形(判定が通っても手本にならない)。
    読んで答える軌跡だけを採る。
    """
    empty = {"task": "H16", "turns": 1, "truncated": False,
             "messages": [{"role": "user", "content": "教えて"},
                          {"role": "assistant", "content": "3 回です"}]}
    assert mh.pick([empty], per_task=4) == []


def test_読んで答える軌跡は採る():
    got = mh.pick([_row("H16", 3, [("read_file", {"path": "a.py"}),
                                   ("finish", {"summary": "読みました"})])], per_task=4)
    assert len(got) == 1


def test_作業場の外は全部守る():
    """**軌跡を捨てるだけでは足りない。ファイルを戻すこと。**

    2026-09-09 に実害。採取中のエージェントが `jarvis/tools.py` を書き換え、
    recall_fact に類似度の**上限**を足して記憶機能を壊した。完全一致の
    問い合わせが上限を超えて除外され、「見つからなかった」と答えるようになった。
    `files_changed` を見て軌跡は捨てていたが、ファイルを戻していなかった。
    """
    _require_driver()
    guarded = harvest._guarded_files()
    names = {p.relative_to(REPO).as_posix() for p in guarded}
    assert "jarvis/tools.py" in names, "production コードが守られていない"
    assert "sandbox/_tasks/driver.py" in names, "評価の課題定義が守られていない"
    assert "trainbox/_tasks/tasks.py" in names, "学習の課題定義が守られていない"
    # **作業場そのものは守らない。** ここは書き換えてもらう場所。
    assert "trainbox/temps.py" not in names, "作業場を守ってしまっている"


def test_守る対象に生成物を含めない():
    """毎回変わるものを控えると、触られたと誤検知する。"""
    names = {p.relative_to(REPO).as_posix() for p in harvest._guarded_files()}
    assert not any(n.startswith("train/outputs") for n in names)
    assert not any(n.startswith("train/data") for n in names)
    assert not any("unsloth_compiled_cache" in n for n in names)
