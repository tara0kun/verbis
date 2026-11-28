"""計測条件が CSV に残ることを守る。

なぜ要るか
----------
2026-09-06 に実際に困った。README の推奨表にある `base` の数字が
**道具 8 個時代のものか 11 個時代のものか、CSV から判別できなかった。**
道具の数は成績を動かす(道具税)ので、構成の違う数字を並べると
モデルの差を見ているつもりで別のものを見ることになる。

`eval/harness.py` には最初から `.meta.json` の相棒があり、
`bench/results/*.env.txt` にも指紋があった。**無かったのは
probe / capability / unknown / backchannel / calc_accuracy の 5 つ**である。
"""

from __future__ import annotations

import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from eval.conditions import conditions, ollama_version  # noqa: E402

#: 条件を行に添えるべき採点器。**harness.py は .meta.json を持つので対象外。**
HARNESSES = (
    "eval/probe.py",
    "eval/capability.py",
    "eval/unknown.py",
    "eval/backchannel.py",
    "eval/code_probe.py",
    "bench/calc_accuracy.py",
)


def test_conditions_carry_what_moves_the_score():
    """**成績を動かすもの**が全部入っていること。"""
    row = conditions("jarvis-v18")
    assert row["model"] == "jarvis-v18"
    assert row["tools_count"] == 11
    assert row["system_prompt_chars"] > 0
    assert row["ollama_version"]
    assert row["measured_at"]


def test_tools_can_be_overridden_for_code_work():
    """コード作業は道具が別。**既定のまま記録すると嘘になる。**"""
    from jarvis import codeagent

    row = conditions("x", tools=codeagent.AGENT_TOOLS, system=codeagent._SYSTEM)
    assert row["tools_count"] == len(codeagent.AGENT_TOOLS)
    assert row["tools_count"] != 11
    assert row["system_prompt_chars"] == len(codeagent._SYSTEM)


def test_version_is_a_string_even_when_ollama_is_missing():
    """取れなくても落ちない。**空欄と「取れなかった」を混ぜない。**"""
    assert isinstance(ollama_version(), str)
    assert ollama_version()


def test_every_harness_attaches_the_conditions():
    """**採点器が条件を添え忘れていないこと。**

    足し忘れると、その版の数字だけ後から比較できなくなる。
    """
    missing = []
    for name in HARNESSES:
        text = (REPO / name).read_text(encoding="utf-8")
        if "conditions(" not in text or "from eval.conditions import" not in text:
            missing.append(name)
    assert not missing, f"条件を添えていない: {missing}"


def test_code_probe_records_the_code_toolset():
    """1 手目の設問集は**コードの道具 6 個**で測っている。

    家事の 11 個として記録すると、後から読んだ人が別の実験と並べてしまう。
    """
    text = (REPO / "eval" / "code_probe.py").read_text(encoding="utf-8")
    assert "tools=codeagent.AGENT_TOOLS" in text
    assert "system=codeagent._SYSTEM" in text


def test_harness_keeps_its_sidecar_instead():
    """`harness.py` は `.meta.json` を書く。**二重に持たせない。**"""
    text = (REPO / "eval" / "harness.py").read_text(encoding="utf-8")
    assert "meta_path.write_text" in text
    assert "tool_names" in text
    assert "collect_fingerprint" in text
