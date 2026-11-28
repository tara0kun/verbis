"""コード作業の学習データと、焼くときのプロファイルを検証する。

モデルを起動しないので速い。

守りたいのは 2 つ。

1. **焼く相手と推論の条件が一致していること。**
   家事とコードでは SYSTEM も道具も違う。混ざったまま焼くと効果が測れない。
   このリポジトリは既に一度踏んでいる(2026-08-24、v0: 36/70 -> 25/70)。
2. **逆向きの重りが残っていること。**
   「常に run_tests」を教えてしまうと、測っているのが能力ではなく癖になる。
   実際に v1 でそれが起きた(範囲の外 3/4 -> 0/4)。
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train"))

#: いま焼く版。**v1/v2/v4/v5 は反証の記録として残す。**
#:
#: v5 まで焼いてから v3 に戻した。v4/v5 は「軌跡の形を散らす」ための版で、
#: 中くらいの軌跡(道具 2〜5 回)24 件と `write_file` の手本を足したが、
#: 3 種ずつの帯で **52 問は 47 で頭打ち、12 課題は 8〜9 から 6〜8 へ下がった。**
DATA = REPO / "train" / "data" / "codetools_v3.jsonl"


def _rows(path: pathlib.Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


if not DATA.exists():
    # 公開版では学習データの実ファイル(train/data/)を省いている。
    pytest.skip("学習データの実ファイルが無い(公開版では非公開)", allow_module_level=True)

ROWS = _rows(DATA)


def _first_tool(row: dict) -> str | None:
    for message in row["messages"]:
        for call in message.get("tool_calls") or []:
            return call["function"]["name"]
    return None


# --------------------------------------------------------------------------
# 焼く条件
# --------------------------------------------------------------------------

def test_profile_switches_both_system_and_tools():
    """**SYSTEM と道具は必ず一緒に切り替わること。**

    片方だけ切り替わると、学習と推論でプロンプトが別物になる。
    """
    import train_lora

    from jarvis import codeagent
    from jarvis.persona import SYSTEM_PROMPT
    from jarvis.tools import TOOLS

    train_lora.set_profile("code")
    assert train_lora._ACTIVE_SYSTEM == codeagent._SYSTEM
    assert len(train_lora._ACTIVE_TOOLS) == len(codeagent.AGENT_TOOLS)

    train_lora.set_profile("home")
    assert train_lora._ACTIVE_SYSTEM == SYSTEM_PROMPT
    assert len(train_lora._ACTIVE_TOOLS) == len(TOOLS)


def test_profile_rejects_an_unknown_name():
    """知らない名前で黙って家事のまま焼かないこと。"""
    import train_lora

    with pytest.raises(SystemExit):
        train_lora.set_profile("なにか")
    train_lora.set_profile("home")


def test_the_two_profiles_are_actually_different():
    """家事とコードが同じなら、切り替える意味がない。"""
    from jarvis import codeagent
    from jarvis.persona import SYSTEM_PROMPT
    from jarvis.tools import TOOLS

    assert codeagent._SYSTEM != SYSTEM_PROMPT
    home = {(t.get("function") or {}).get("name") for t in TOOLS}
    code = {(t.get("function") or {}).get("name") for t in codeagent.AGENT_TOOLS}
    assert not (home & code), f"道具名が重なっている: {home & code}"


def test_code_probe_is_guarded_by_the_contamination_gate():
    """**1 手目 44 問が番人の対象に入っていること。**

    物差しとして使うのに対象外だと、汚染したまま焼ける。
    相槌 22 問が 2026-09-03 まで実際にその状態だった。
    """
    import train_lora

    names = [name for name, _ in train_lora.HELD_OUT_SETS]
    assert "code_probe.jsonl" in names


# --------------------------------------------------------------------------
# データの中身
# --------------------------------------------------------------------------

def test_every_tool_used_exists_in_the_code_toolset():
    """**家事の道具を教えていないこと。** 推論時には存在しない。"""
    from jarvis import codeagent

    known = {(t.get("function") or {}).get("name") for t in codeagent.AGENT_TOOLS}
    for row in ROWS:
        for message in row["messages"]:
            for call in message.get("tool_calls") or []:
                assert call["function"]["name"] in known, call["function"]["name"]


def test_run_tests_always_carries_a_target():
    """**v18 が踏んだ穴を教え込まないこと。**

    対象なしの run_tests は実測でリポジトリ全体 841 件・194 秒かかった。
    """
    for row in ROWS:
        for message in row["messages"]:
            for call in message.get("tool_calls") or []:
                if call["function"]["name"] == "run_tests":
                    target = (call["function"]["arguments"] or {}).get("target")
                    assert str(target or "").strip(), row["messages"][0]["content"]


def test_counterweights_are_present():
    """**「常に流す」を覚えさせない。**

    名指しなら読む、場所が不明なら探す、範囲外なら断る、が同じデータに要る。
    v1 でこれが足りず、範囲の外が 3/4 -> 0/4 に崩れた。
    """
    tools = [_first_tool(r) for r in ROWS]
    assert tools.count("read_file") >= 6
    assert tools.count("find_in_repo") >= 5
    assert tools.count("finish") >= 10


def test_run_tests_is_not_the_majority():
    """流す例が過半を占めないこと。**過剰発火は件数の偏りから来る。**"""
    tools = [_first_tool(r) for r in ROWS]
    assert tools.count("run_tests") < len(ROWS) / 2


def test_some_rows_call_no_tool_at_all():
    """聞かれただけで道具を呼ばない例が要る。"""
    assert sum(1 for r in ROWS if _first_tool(r) is None) >= 6


def test_utterances_are_unique():
    said = [r["messages"][0]["content"] for r in ROWS]
    assert len(said) == len(set(said))


def test_held_out_sets_are_not_contaminated():
    """**44 問と 12 課題の両方**に対して著者基準 0.50 を満たすこと。"""
    from generate_data import _similar

    held: list[str] = [
        json.loads(line)["user"]
        for line in (REPO / "eval" / "code_probe.jsonl").read_text(
            encoding="utf-8").splitlines()
        if line.strip()
    ]
    driver = (REPO / "sandbox" / "_tasks" / "driver.py").read_text(encoding="utf-8")
    held += [
        line.strip().strip('"')
        for line in driver.splitlines()
        if line.strip().startswith('"') and "sandbox/" in line
    ]

    worst, pair = 0.0, ("", "")
    for row in ROWS:
        said = row["messages"][0]["content"]
        for other in held:
            score = _similar(said, other)
            if score > worst:
                worst, pair = score, (said, other)
    assert worst < 0.50, f"{worst:.2f}: {pair[0]!r} <- {pair[1]!r}"


def test_probe_and_training_use_different_directory_names():
    """設問集と学習で**同じディレクトリ名を使わない**。

    同じ名前を使うと、覚えたのが振る舞いなのか名前なのか分からなくなる。
    """
    probe_dirs = {"app", "core", "backend", "lib", "service", "web", "domain",
                  "adapters"}
    for row in ROWS:
        said = row["messages"][0]["content"]
        for name in probe_dirs:
            assert f"{name}/" not in said and f" {name} " not in said, (name, said)


def test_earlier_versions_are_kept_as_records_of_falsifications():
    """**v1 と v2 は消さない。** どちらも何が壊れたかの記録である。

    v1 は範囲の外が 3/4 から 0/4 に崩れた版(run_tests の過剰発火)。
    v2 は 1 手目では最良になったが、12 課題で 1 手完了を名乗った版。
    """
    v1 = REPO / "train" / "data" / "codetools_v1.jsonl"
    v2 = REPO / "train" / "data" / "codetools_v2.jsonl"
    v3 = REPO / "train" / "data" / "codetools_v3.jsonl"
    assert v1.is_file() and len(_rows(v1)) == 50
    assert v2.is_file() and len(_rows(v2)) == 62
    # v3 は軌跡の長さが 1 手と 6〜7 手の 2 種類しか無かった版。
    assert v3.is_file() and len(_rows(v3)) == 62
    # v4 は**名指しされたのに範囲全体を流す形**を入れてしまった版。
    # 52 問の「名指しされた場所へ行く」が 10/10 から 7/10 に落ちた。
    v4 = REPO / "train" / "data" / "codetools_v4.jsonl"
    assert v4.is_file() and len(_rows(v4)) == 86
    # v5 は v4 のその 3 行を直した版。名指しは 10/10 に戻ったが、
    # **v3 も元から 10/10 だった。** 12 課題の帯は 8〜9 -> 6〜8 で、
    # 「中くらいの軌跡を足す」筋は上回った証拠を出せなかった。
    v5 = REPO / "train" / "data" / "codetools_v5.jsonl"
    assert v5.is_file() and len(_rows(v5)) == 86
    # v6 は「探した結果を使って直す」軌跡を 6 件足した版。
    # **狙った T15 は動かなかった。** replace の次の手が
    # 「同じファイルをもう一度」0% -> 22% になっても振る舞いは変わらない。
    v6 = REPO / "train" / "data" / "codetools_v6.jsonl"
    assert v6.is_file() and len(_rows(v6)) == 68


def test_trajectories_end_after_the_tests_go_green():
    """**finish はテストが緑になってから。**

    v1/v2 の軌跡は道具 1〜2 回で要約して終わっていた。
    実測(2026-09-08)で jarvis-code-v1e6 が T6 と T7b を
    **1 手**で「成功」と申告して終えた。
    """
    arcs = [r for r in ROWS if r["category"] == "code_arc"]
    assert len(arcs) >= 10
    for row in arcs:
        names = [
            c["function"]["name"]
            for m in row["messages"] for c in (m.get("tool_calls") or [])
        ]
        assert names[-1] == "finish", row["messages"][0]["content"]
        # finish の直前は run_tests で、その結果が「すべて成功」であること。
        texts = [m.get("content") or "" for m in row["messages"]
                 if m.get("role") == "tool"]
        assert any("すべて成功" in x for x in texts), row["messages"][0]["content"]
        assert names.count("run_tests") >= 2, "直す前と後の両方で流していない"


def test_arcs_are_long_enough_to_teach_persistence():
    """**短い軌跡は「1 回呼んだら終わってよい」を教える。**"""
    arcs = [r for r in ROWS if r["category"] == "code_arc"]
    for row in arcs:
        assert len(row["messages"]) >= 9, row["messages"][0]["content"]


def test_some_arcs_keep_going_after_a_setback():
    """テストがまだ赤い / 置換に失敗した、から先へ進む例があること。"""
    arcs = [r for r in ROWS if r["category"] == "code_arc"]
    after_red = 0
    for row in arcs:
        tool_texts = [m.get("content") or "" for m in row["messages"]
                      if m.get("role") == "tool"]
        # 「失敗」を受け取ったあとに、まだ道具を呼んでいるか
        for text in tool_texts[:-1]:
            if "失敗" in text and "すべて成功" not in text:
                after_red += 1
                break
    assert after_red >= 4, "つまずいてから続ける例が足りない"


# --------------------------------------------------------------------------
# 軌跡の形
#
# **「長さを散らす」という要求はここから外した。** v4/v5 で試して、
# 3 種ずつの帯で上回らなかった(12 課題 8〜9 -> 6〜8)。
# 残すのは長さによらず成り立つ規則だけにする。
# --------------------------------------------------------------------------

def _tool_count(row: dict) -> int:
    return sum(len(m.get("tool_calls") or []) for m in row["messages"])







def test_名指しされたら範囲全体を流さない():
    """**ファイルを名指しされている行で、範囲だけを対象にしない。**

    v4 の「作る形」は `units/convert.py` と名指しされながら 1 手目に
    `run_tests(target="units")` を打っていた。2026-09-08 の 52 問で
    「名指しされた場所へ行く」が 10/10 から 7/10 に落ち、外した 3 件は
    すべて `run_tests(target='<範囲>')` と答えている。
    **モデルはここに入れた形を覚えただけだった。**
    """
    for row in ROWS:
        said = row["messages"][0]["content"]
        named = [w.strip("、。") for w in said.replace("　", " ").split()
                 if ".py" in w]
        if not named:
            continue
        # **1 手目だけを見る。** 直したあとの確認で範囲を流すのは筋が通る
        # (巻き添えで壊していないかを見る)。問題は最初の一歩のほう。
        first = next(
            (c for m in row["messages"] for c in (m.get("tool_calls") or [])),
            None,
        )
        if first is None or first["function"]["name"] != "run_tests":
            continue
        target = first["function"]["arguments"].get("target", "")
        assert "/" in target or target.endswith(".py"), (
            f"名指し({named[0]})なのに 1 手目で範囲 {target!r} を流している: {said}"
        )


def _tool_names(row: dict) -> list[str]:
    return [c["function"]["name"]
            for m in row["messages"] for c in (m.get("tool_calls") or [])]




