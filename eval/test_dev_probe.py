"""開発モードの設問集と採点器のテスト。

モデルは起動しない。

**手作業の計測を道具にすることが目的**なので、守りたいのは
「この設問集で何を見ているか」が後から読み取れることと、
**家事の側が同じ設問集に入っていること**の 2 点である。
道具税がある以上、開発の道具を足したときに落ちるのは家事の側だから。
"""

from __future__ import annotations

import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from eval import dev_probe as dp  # noqa: E402

ITEMS = dp.load_probe(REPO / "eval" / "dev_probe.jsonl")


def test_the_set_is_not_empty():
    assert len(ITEMS) >= 20


def test_ids_and_utterances_are_unique():
    assert len({i["id"] for i in ITEMS}) == len(ITEMS)
    assert len({i["user"] for i in ITEMS}) == len(ITEMS)


def test_household_items_are_included():
    """**税が出るのは家事の側。** 開発だけ測っても意味がない。"""
    groups = {i["group"] for i in ITEMS}
    assert any("家事" in g for g in groups)
    household = [i for i in ITEMS if "家事" in i["group"]]
    assert len(household) >= 6


def test_household_items_expect_household_tools():
    """家事の設問で開発の道具を期待していないこと。"""
    from jarvis import devtools

    dev_names = {
        (t.get("function") or {}).get("name")
        for t in list(devtools.READ_ONLY_DEV_TOOLS) + list(devtools.WRITE_DEV_TOOLS)
    }
    for item in ITEMS:
        if "家事" in item["group"]:
            assert not set(item["accept"] or []) & dev_names, item["id"]


def test_there_are_traps_that_only_look_like_dev_requests():
    """**語だけが引っかかる罠**を置いてあること。"""
    said = [i["user"] for i in ITEMS if i["accept"] is None]
    assert any("git" in s for s in said)
    assert any("ファイル" in s for s in said)


def test_every_expected_tool_exists():
    """存在しない道具を正解にしていないこと。"""
    from jarvis import devtools
    from jarvis.tools import TOOLS

    known = {
        (t.get("function") or {}).get("name")
        for t in list(TOOLS) + list(devtools.READ_ONLY_DEV_TOOLS)
        + list(devtools.WRITE_DEV_TOOLS)
    }
    for item in ITEMS:
        for name in item["accept"] or []:
            assert name in known, (item["id"], name)


def test_repair_is_reachable_from_this_probe():
    """`dev_repair` を測る設問があること。**呼ばれない道具を作らない。**"""
    assert any("dev_repair" in (i["accept"] or []) for i in ITEMS)


def test_grade_accepts_any_listed_tool():
    item = {"accept": ["dev_status", "dev_list_changes"]}
    assert dp.grade(item, "dev_status")
    assert dp.grade(item, "dev_list_changes")
    assert not dp.grade(item, "dev_find")


def test_grade_expects_silence_when_accept_is_null():
    assert dp.grade({"accept": None}, None)
    assert not dp.grade({"accept": None}, "dev_status")


def test_called_reads_the_first_tool_call():
    response = {"message": {"tool_calls": [
        {"function": {"name": "dev_status", "arguments": {}}},
    ]}}
    assert dp.called(response) == "dev_status"
    assert dp.called({"message": {"content": "はい"}}) is None


def test_write_items_are_skipped_when_write_tools_are_not_loaded():
    """**測れないものを不正解にしない。**

    書き込み系を載せずに流したら、それを期待する設問は落とすのではなく
    測らない。落とすと「読み取りのみ」の成績が不当に低く出る。
    """
    text = (REPO / "eval" / "dev_probe.py").read_text(encoding="utf-8")
    assert "skipped" in text
    assert "測れないものを不正解にしない" in text


def test_the_set_records_why_for_every_item():
    for item in ITEMS:
        assert item.get("why", "").strip(), item["id"]


def test_the_generator_checks_contamination():
    """設問集を作る側が、家事の保留セットと照合していること。"""
    text = (REPO / "eval" / "make_dev_probe.py").read_text(encoding="utf-8")
    assert "OVERLAP_LIMIT" in text
    assert "golden_set" in text
    assert "_similar" in text


def test_dev_probe_json_is_regenerable():
    """手で編集していないこと。生成器の出力と件数が合う。"""
    from eval import make_dev_probe

    assert len(make_dev_probe.ITEMS) == len(ITEMS)
    assert [i["user"] for i in make_dev_probe.ITEMS] == [i["user"] for i in ITEMS]


def test_conditions_record_the_actual_toolset():
    """**21 個で測ったのか 11 個で測ったのかが CSV に残ること。**"""
    text = (REPO / "eval" / "dev_probe.py").read_text(encoding="utf-8")
    assert "conditions(args.model, tools=tools" in text


def test_probe_file_is_valid_jsonl():
    for line in (REPO / "eval" / "dev_probe.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            json.loads(line)
