"""12 課題の分解能を測る道具のテスト。

モデルは動かさない。`sandbox/_tasks/result_*.json` の読み方と、
「割れた課題」の数え方だけを見る。
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

try:
    from eval import task_stability as ts  # noqa: E402
except ModuleNotFoundError:
    # 公開版では評価課題(sandbox/)を省いており、task_stability が
    # 課題一覧(driver)を読めない。
    pytest.skip("評価課題が無い(公開版では非公開)", allow_module_level=True)


def _write(tmp: pathlib.Path, model: str, verdicts: dict[str, str]) -> None:
    for task, verdict in verdicts.items():
        (tmp / f"result_{task}_{model}.json").write_text(
            json.dumps({"task": task, "model": model, "verdict": verdict}),
            encoding="utf-8",
        )


def _all(verdict: str) -> dict[str, str]:
    return dict.fromkeys(ts.TASKS, verdict)


def test_課題の並びがドライバと揃っている():
    """**片方だけ増えると黙って数が合わなくなる。**"""
    source = (REPO / "sandbox" / "_tasks" / "driver.py").read_text(encoding="utf-8")
    for task in ts.TASKS:
        assert f'"{task}": {{' in source, f"driver.py に {task} が無い"


def test_全部一致なら割れた課題は無い(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "SP", tmp_path)
    for model in ("a", "b", "c"):
        _write(tmp_path, model, _all("PASS"))
    n = len(ts.TASKS)
    split, totals, agree = ts.unstable_tasks(["a", "b", "c"])
    assert split == []
    assert totals == [n, n, n]
    assert agree == [n, n, n]


def test_課題が1つ割れたら1件と数える(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "SP", tmp_path)
    _write(tmp_path, "a", _all("PASS"))
    _write(tmp_path, "b", {**_all("PASS"), "T7b": "FAIL"})
    _write(tmp_path, "c", _all("PASS"))
    n = len(ts.TASKS)
    split, totals, agree = ts.unstable_tasks(["a", "b", "c"])
    assert split == ["T7b"]
    assert totals == [n, n - 1, n]
    # a-b, a-c, b-c
    assert agree == [n - 1, n, n - 1]


def test_結果が欠けていたら黙って通さない(tmp_path, monkeypatch):
    """**そろっていない結果から帯を作らせない。**"""
    monkeypatch.setattr(ts, "SP", tmp_path)
    _write(tmp_path, "a", _all("PASS"))
    partial = _all("PASS")
    partial.pop("T11")
    _write(tmp_path, "b", partial)
    split, totals, agree = ts.unstable_tasks(["a", "b"])
    assert (split, totals, agree) == ([], [], [])


def test_そろっていなければ終了コードで知らせる(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ts, "SP", tmp_path)
    code = ts.main(["--family", "無い版1", "無い版2"])
    assert code == 1
    assert "そろっていない" in capsys.readouterr().out


@pytest.mark.parametrize("model", ["jarvis-code-v3e4", "jarvis-v18"])
def test_実際の結果が読める(model):
    """記録が消えていたら気づけるようにしておく。"""
    got = ts.verdicts(model)
    if got is None:
        pytest.skip(f"{model} の結果が無い(計測前)")
    assert set(got) == set(ts.TASKS)
    assert set(got.values()) <= {"PASS", "FAIL"}


# --------------------------------------------------------------------------
# 52 問の側
# --------------------------------------------------------------------------

def _write_probe(tmp: pathlib.Path, model: str, passed: dict[str, bool],
                 groups: dict[str, str]) -> None:
    import csv

    path = tmp / f"codeprobe-{model}_20260908-000000.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "group", "passed"])
        writer.writeheader()
        for probe_id, ok in passed.items():
            writer.writerow({"id": probe_id, "group": groups[probe_id],
                             "passed": str(ok)})


def test_52問も割れた設問を数えられる(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "RESULTS", tmp_path)
    groups = {"cp001": "名指し", "cp002": "名指し", "cp029": "聞かれただけ"}
    _write_probe(tmp_path, "a", {"cp001": True, "cp002": True, "cp029": True}, groups)
    _write_probe(tmp_path, "b", {"cp001": True, "cp002": True, "cp029": False}, groups)
    split, totals, agree, by_group = ts.unstable_probe(["a", "b"])
    assert split == ["cp029"]
    assert totals == [3, 2]
    assert agree == [2]
    # **どの群が揺れているかが出ること。** ここが分からないと群の増減を読めない
    assert by_group == {"聞かれただけ": 1}


def test_52問の結果が無ければ空を返す(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "RESULTS", tmp_path)
    assert ts.probe_rows("無い版") is None
    assert ts.unstable_probe(["無い版", "他"]) == ([], [], [], {})


def test_52問はいちばん新しい1本を読む(tmp_path, monkeypatch):
    """**同じ版を何度も測ってある。** 古い結果と混ぜない。"""
    import csv

    monkeypatch.setattr(ts, "RESULTS", tmp_path)
    for stamp, ok in (("20260101-000000", "False"), ("20260908-120000", "True")):
        path = tmp_path / f"codeprobe-m_{stamp}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "group", "passed"])
            writer.writeheader()
            writer.writerow({"id": "cp001", "group": "名指し", "passed": ok})
    assert ts.probe_rows("m") == {"cp001": (True, "名指し")}
