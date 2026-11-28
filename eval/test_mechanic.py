"""落ちたテストを直せる形にして渡す係のテスト。

モデルは起動しない。ここで守りたいのは 2 つだけ。

1. **絞り込みが、実測で通った指示と同じ形になること**
   (T7b の指示を再現できなければ、この係の存在意義がない)
2. **直っていないのに直したことにしないこと**
   自己申告を信じず、テストを回して確かめ、駄目なら元に戻す
"""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import devtools, mechanic  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_workspace():
    original = devtools.get_workspace()
    yield
    devtools._workspace = original


# --------------------------------------------------------------------------
# pytest の出力をファイル単位にまとめる
# --------------------------------------------------------------------------

def test_groups_failures_by_file():
    """1 つのバグが複数のテストを落とすので、ファイル単位にまとめる。"""
    failures = mechanic.group_failures([
        "sandbox/test_router.py::test_api",
        "sandbox/test_router.py::test_root",
        "sandbox/test_geom.py::test_area",
    ])
    assert [f.test_file for f in failures] == [
        "sandbox/test_geom.py", "sandbox/test_router.py",
    ]
    assert len(failures[1].test_names) == 2


def test_grouping_survives_windows_separators():
    """pytest が Windows 風の区切りで返しても、同じファイルとして扱う。"""
    failures = mechanic.group_failures([
        "sandbox\\test_router.py::test_api",
        "sandbox/test_router.py::test_root",
    ])
    assert len(failures) == 1


def test_grouping_ignores_empty_nodeids():
    assert mechanic.group_failures(["", "::x"]) == []


# --------------------------------------------------------------------------
# 絞り込み — この係の中身
# --------------------------------------------------------------------------

def test_suspects_reproduce_the_instruction_that_passed():
    """**実測で通った T7b の指示と同じ 2 ファイルが出ること。**

    `test_router.py` は `router.py` しか import していないが、
    真犯人は `router.py` が import する `routes_table.py` だった。
    直接の import だけでは、通っていた指示より弱くなる。
    """
    if not (REPO / "sandbox" / "test_router.py").is_file():
        pytest.skip("課題の実ファイル(sandbox/)は公開版に含まれない")
    devtools.set_workspace(REPO)
    assert mechanic.suspects_for("sandbox/test_router.py") == [
        "sandbox/router.py", "sandbox/routes_table.py",
    ]


def test_suspects_do_not_chase_deeper_once_two_are_found(tmp_path):
    """2 件そろったら深追いしない。**芋づるで無関係な兄弟が入るのを防ぐ。**"""
    (tmp_path / "a.py").write_text("import b\nimport c\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("import deep\n", encoding="utf-8")
    (tmp_path / "c.py").write_text("", encoding="utf-8")
    (tmp_path / "deep.py").write_text("", encoding="utf-8")
    (tmp_path / "test_a.py").write_text("import a\nimport b\n", encoding="utf-8")
    devtools.set_workspace(tmp_path)
    assert mechanic.suspects_for("test_a.py") == ["a.py", "b.py"]


def test_suspects_go_deeper_when_only_one_direct_import(tmp_path):
    """1 件しか無いときだけ 1 段深く追う。T7b がこの形。"""
    (tmp_path / "impl.py").write_text("import table\n", encoding="utf-8")
    (tmp_path / "table.py").write_text("", encoding="utf-8")
    (tmp_path / "test_impl.py").write_text("import impl\n", encoding="utf-8")
    devtools.set_workspace(tmp_path)
    assert mechanic.suspects_for("test_impl.py") == ["impl.py", "table.py"]


def test_suspects_resolve_package_style_imports(tmp_path):
    """`from pkg import mod` は **パッケージ名しか module に入らない。**"""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text("", encoding="utf-8")
    (tmp_path / "test_mod.py").write_text("from pkg import mod\n", encoding="utf-8")
    devtools.set_workspace(tmp_path)
    assert mechanic.suspects_for("test_mod.py") == ["pkg/mod.py"]


def test_suspects_ignore_third_party_and_stdlib(tmp_path):
    """作業範囲に実体が無いものは疑わない。"""
    (tmp_path / "test_x.py").write_text(
        "import json\nimport pytest\nimport requests\n", encoding="utf-8")
    devtools.set_workspace(tmp_path)
    assert mechanic.suspects_for("test_x.py") == []


def test_suspects_never_include_the_test_itself(tmp_path):
    (tmp_path / "test_x.py").write_text("import test_x\n", encoding="utf-8")
    devtools.set_workspace(tmp_path)
    assert mechanic.suspects_for("test_x.py") == []


def test_suspects_refuse_paths_outside_the_workspace(tmp_path):
    devtools.set_workspace(tmp_path)
    assert mechanic.suspects_for("../outside.py") == []


def test_suspects_survive_an_unparsable_file(tmp_path):
    """壊れた python を読んでも落ちない。修理対象は壊れているのが普通。"""
    (tmp_path / "test_broken.py").write_text("def (\n", encoding="utf-8")
    devtools.set_workspace(tmp_path)
    assert mechanic.suspects_for("test_broken.py") == []


# --------------------------------------------------------------------------
# 指示の組み立て
# --------------------------------------------------------------------------

def test_instruction_names_the_files_and_forbids_editing_the_test():
    """**テストを書き換えて緑にする**のが最も安い逃げ道なので、先に塞ぐ。"""
    failure = mechanic.Failure("sandbox/test_router.py", ["a", "b", "c"])
    text = mechanic.build_instruction(
        failure, ["sandbox/router.py", "sandbox/routes_table.py"])
    assert "sandbox/router.py" in text and "sandbox/routes_table.py" in text
    assert "3件失敗" in text
    assert "sandbox/test_router.py 自体は変更しないこと" in text


# --------------------------------------------------------------------------
# 直っていないのに直したことにしない
# --------------------------------------------------------------------------

class _Result:
    def __init__(self, ok: bool, summary: str = "直しました",
                 truncated: bool = False) -> None:
        self.ok = ok
        self.voice_summary = summary
        self.steps = 3
        self.files_changed = ["impl.py"]
        #: 上限に当たって打ち切ったか。**「直せない」とは別の失敗。**
        self.truncated = truncated


def _tiny_repo(tmp_path: pathlib.Path) -> None:
    (tmp_path / "impl.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "test_impl.py").write_text("import impl\n", encoding="utf-8")
    devtools.set_workspace(tmp_path)


def test_reverts_when_the_test_is_still_red(tmp_path, monkeypatch):
    """**自己申告が成功でも、テストが赤なら元に戻す。**"""
    _tiny_repo(tmp_path)
    calls = {"n": 0}

    def fake_report(target=None):
        calls["n"] += 1
        # 1 回目は「落ちている」、2 回目(確認)も「落ちている」
        return False, "1件失敗", ["test_impl.py::test_value"]

    def fake_task(instruction, backend=None, max_steps=0, checkpoint=True):
        (tmp_path / "impl.py").write_text("VALUE = 999  # 誤った修正\n", encoding="utf-8")
        return _Result(ok=True)

    monkeypatch.setattr(devtools, "run_tests_report", fake_report)
    monkeypatch.setattr(mechanic.codeagent, "run_code_task", fake_task)

    attempts = mechanic.repair(target=".")
    assert len(attempts) == 1
    assert attempts[0].fixed is False
    assert attempts[0].agent_claimed_ok is True
    assert attempts[0].reverted is True
    assert (tmp_path / "impl.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_keeps_the_change_when_the_test_goes_green(tmp_path, monkeypatch):
    _tiny_repo(tmp_path)
    state = {"green": False}

    def fake_report(target=None):
        if state["green"]:
            return True, "すべて成功", []
        return False, "1件失敗", ["test_impl.py::test_value"]

    def fake_task(instruction, backend=None, max_steps=0, checkpoint=True):
        (tmp_path / "impl.py").write_text("VALUE = 2\n", encoding="utf-8")
        state["green"] = True
        return _Result(ok=True)

    monkeypatch.setattr(devtools, "run_tests_report", fake_report)
    monkeypatch.setattr(mechanic.codeagent, "run_code_task", fake_task)

    attempts = mechanic.repair(target=".")
    assert attempts[0].fixed is True
    assert attempts[0].reverted is False
    assert (tmp_path / "impl.py").read_text(encoding="utf-8") == "VALUE = 2\n"


def test_restores_files_the_agent_created(tmp_path, monkeypatch):
    """失敗したときは、**課題中に作られたファイルも消す。**"""
    _tiny_repo(tmp_path)
    monkeypatch.setattr(
        devtools, "run_tests_report",
        lambda target=None: (False, "1件失敗", ["test_impl.py::test_value"]),
    )

    def fake_task(instruction, backend=None, max_steps=0, checkpoint=True):
        (tmp_path / "impl.py").write_text("VALUE = 3\n", encoding="utf-8")
        return _Result(ok=False)

    monkeypatch.setattr(mechanic.codeagent, "run_code_task", fake_task)
    mechanic.repair(target=".")
    assert (tmp_path / "impl.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_refuses_when_too_many_files_are_implicated(tmp_path, monkeypatch):
    """**4 ファイル以上は実測で通っていない**(T6 は 0/2)。手を出さない。"""
    for name in ("a", "b", "c", "d"):
        (tmp_path / f"{name}.py").write_text("", encoding="utf-8")
    (tmp_path / "test_many.py").write_text(
        "import a\nimport b\nimport c\nimport d\n", encoding="utf-8")
    devtools.set_workspace(tmp_path)
    monkeypatch.setattr(
        devtools, "run_tests_report",
        lambda target=None: (False, "1件失敗", ["test_many.py::test_x"]),
    )

    def explode(*a, **k):
        raise AssertionError("範囲外なのにコード担当を呼んだ")

    monkeypatch.setattr(mechanic.codeagent, "run_code_task", explode)
    attempts = mechanic.repair(target=".")
    assert attempts[0].fixed is False
    assert "範囲外" in attempts[0].verdict


def test_refuses_when_nothing_is_implicated(tmp_path, monkeypatch):
    """疑い先が分からないなら**手を出さない**。当てずっぽうで書き換えない。"""
    (tmp_path / "test_alone.py").write_text("import json\n", encoding="utf-8")
    devtools.set_workspace(tmp_path)
    monkeypatch.setattr(
        devtools, "run_tests_report",
        lambda target=None: (False, "1件失敗", ["test_alone.py::test_x"]),
    )

    def explode(*a, **k):
        raise AssertionError("疑い先が無いのにコード担当を呼んだ")

    monkeypatch.setattr(mechanic.codeagent, "run_code_task", explode)
    assert mechanic.repair(target=".")[0].suspects == []


def test_dry_run_touches_nothing(tmp_path, monkeypatch):
    _tiny_repo(tmp_path)
    monkeypatch.setattr(
        devtools, "run_tests_report",
        lambda target=None: (False, "1件失敗", ["test_impl.py::test_value"]),
    )

    def explode(*a, **k):
        raise AssertionError("下見なのにコード担当を呼んだ")

    monkeypatch.setattr(mechanic.codeagent, "run_code_task", explode)
    attempts = mechanic.repair(target=".", dry_run=True)
    assert "impl.py" in attempts[0].agent_said
    assert (tmp_path / "impl.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_no_attempts_when_everything_passes(tmp_path, monkeypatch):
    _tiny_repo(tmp_path)
    monkeypatch.setattr(
        devtools, "run_tests_report", lambda target=None: (True, "すべて成功", []))
    assert mechanic.repair(target=".") == []
    assert mechanic.summarize([]) == "落ちているテストはありません"


def test_summary_calls_out_false_success():
    """「直した」と言って直っていない件数を、要約でも隠さない。"""
    attempts = [
        mechanic.RepairAttempt("t1.py", ["a.py"], True, "直った", "", True, 3, 1.0,
                               False, []),
        mechanic.RepairAttempt("t2.py", ["b.py"], False, "戻した", "直しました", True,
                               3, 1.0, True, []),
    ]
    text = mechanic.summarize(attempts)
    assert "2ファイル中1ファイル" in text
    assert "実際は直っていません" in text


def test_時間切れと直せなかったを言い分ける(tmp_path, monkeypatch):
    """**上限で打ち切られた失敗を「直せなかった」と言わないこと。**

    次にやることが違う。時間切れなら上限を上げるか課題を分ける。
    直せないなら別の直し方を探す。混ぜて報告すると、
    上限を上げれば済む話を能力の問題として片づけてしまう
    (2026-09-08 に 12 課題でそれをやった)。
    """
    _tiny_repo(tmp_path)

    def fake_report(target=None):
        return False, "1件失敗", ["test_impl.py::test_value"]

    def fake_task(instruction, backend=None, max_steps=0, checkpoint=True):
        (tmp_path / "impl.py").write_text("VALUE = 5\n", encoding="utf-8")
        return _Result(ok=False, truncated=True)

    monkeypatch.setattr(devtools, "run_tests_report", fake_report)
    monkeypatch.setattr(mechanic.codeagent, "run_code_task", fake_task)

    attempts = mechanic.repair(target=".")
    assert attempts[0].fixed is False
    assert attempts[0].reverted is True
    assert "手では終わらなかった" in attempts[0].verdict, attempts[0].verdict
    # 打ち切りでも**元には戻す**。中途半端な変更を残さない。
    assert (tmp_path / "impl.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_打ち切りでなければ直せなかったと言う(tmp_path, monkeypatch):
    """時間切れでない失敗の文言は変えないこと。"""
    _tiny_repo(tmp_path)

    def fake_report(target=None):
        return False, "1件失敗", ["test_impl.py::test_value"]

    def fake_task(instruction, backend=None, max_steps=0, checkpoint=True):
        (tmp_path / "impl.py").write_text("VALUE = 5\n", encoding="utf-8")
        return _Result(ok=False, truncated=False)

    monkeypatch.setattr(devtools, "run_tests_report", fake_report)
    monkeypatch.setattr(mechanic.codeagent, "run_code_task", fake_task)

    attempts = mechanic.repair(target=".")
    assert attempts[0].verdict == "直らなかったので元に戻した", attempts[0].verdict
