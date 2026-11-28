"""計算ツールのテスト。

なぜこのツールがあるのか
------------------------
実測(`bench/calc_accuracy.py`、**運用と同じ設定**で 40 問)で、
運用モデルのほうが base より算術が悪いと分かった。

                base      jarvis-v2-q4
    割引        6/10      **0/10**
    割り勘     10/10       10/10
    単位換算   10/10        8/10
    税込        6/10        6/10
    合計       32/40       **24/40**

機構は「人格の簡潔さの学習で途中式を書かなくなった」こと。
base は「5270円から527円を引いた4743円」と書いた回だけ正解している。
SYSTEM に「途中式を1つ書け」を足すと 6/20 → 10/20 に戻るが、
base の 12/20 には届かない。**どちらも実用に耐えない**ので計算を外に出す。

道具を足すと 24/40 → **38/40**、割引は 0/10 → 10/10 になった。

安全性
------
音声認識の誤りがそのまま式になる。`eval` は使わず、
許可リストの正規表現 + 自前の AST 評価という二重の防御にしている。
片方だけでは、将来どちらかを緩めたときに任意コード実行に化ける。
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis.tools import CALC_TOOL, calculate  # noqa: E402


# --------------------------------------------------------------------------
# 正しく計算できるか
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2980 * 0.7", "2086"),      # golden g026。base が 2666 と誤答した式
        ("2350 * 1.1", "2585"),      # 税込。実測で最も落ちた族
        ("3800 / 4", "950"),         # 割り勘。base も解けていた族
        ("45 * 1000", "45000"),      # 単位換算
        ("(100 + 50) * 2", "300"),
        ("1200 - 350", "850"),
        ("-5 + 8", "3"),
        ("7 / 2", "3.5"),
    ],
)
def test_四則演算が正しい(expression: str, expected: str) -> None:
    assert expected in calculate(expression)


def test_整数になるときは小数点を出さない() -> None:
    """「950.0円です」は読み上げたときに不自然。"""
    assert "950.0" not in calculate("3800 / 4")
    assert "950" in calculate("3800 / 4")


def test_割り切れないときは丸める() -> None:
    result = calculate("10 / 3")
    assert "3.33" in result
    assert "3.3333" not in result


# --------------------------------------------------------------------------
# 安全性。音声の誤認識がそのまま式になる前提で守る。
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "expression",
    [
        '__import__("os").system("dir")',
        "open('/etc/passwd').read()",
        "1; import os",
        "[].__class__",
        "eval('1+1')",
        "lambda: 1",
        "2 ** 999999",        # 巨大な冪。演算子ごと許していない
        "print(1)",
        "1 if True else 2",
    ],
)
def test_数式以外は実行しない(expression: str) -> None:
    result = calculate(expression)
    assert "です" not in result or "式" in result, result
    assert result.startswith(("数字と四則演算", "式を計算できませんでした", "式が長すぎます"))


def test_ゼロ除算は落ちずに伝える() -> None:
    assert calculate("5 / 0") == "0では割れません"
    assert calculate("5 / (3 - 3)") == "0では割れません"


def test_空の式を拒む() -> None:
    assert calculate("") == "式が空です"
    assert calculate("   ") == "式が空です"


def test_長すぎる式を拒む() -> None:
    """長い式は誤認識か悪意のどちらかで、正当な用途が無い。"""
    assert "長すぎます" in calculate("1+" * 60 + "1")


def test_壊れた式でも例外を投げない() -> None:
    """ツールの失敗は会話として扱う。例外を投げると対話全体が落ちる。"""
    for expression in ("((", "1 +", "* 3", "1 2 3", "()"):
        result = calculate(expression)
        assert isinstance(result, str) and result


# --------------------------------------------------------------------------
# 登録の切り替え
# --------------------------------------------------------------------------

def test_計算ツールが道具に載っている() -> None:
    """2026-08-24 から既定で有効。運用と同じ設定で 40 問測ってから載せた。

      jarvis-v2-q4  道具なし 24/40 (60%) → 道具あり **38/40 (95%)**
      base          道具なし 32/40 (80%) → 道具あり 37/40 (92%)

    割引(×0.7 など)は 0/10 → 10/10。40 問すべてで道具が発火した。
    golden の g025 / g026 / g030 は tool=calculate に再導出してある。
    """
    from jarvis.tools import TOOL_IMPLS, TOOLS

    assert CALC_TOOL is True
    assert "calculate" in {t["function"]["name"] for t in TOOLS}
    assert "calculate" in TOOL_IMPLS


def test_golden_の算術3問が計算ツールを期待している() -> None:
    """道具構成と評価セットを食い違わせないための番人。

    片方だけ変えると、測っている対象が本番と別物になる。
    """
    import json

    expected = {"g025", "g026", "g030"}
    found = set()
    for line in (REPO / "eval" / "golden_set.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in expected:
            assert row["expect"]["tool"] == "calculate", row["id"]
            found.add(row["id"])
    assert found == expected, found


def test_環境変数で有効にすると整合したまま載る() -> None:
    """TOOLS と TOOL_IMPLS と権限分類の不変条件は import 時に検査される。

    別プロセスで読み込むのは、環境変数を見るのが import 時の一度きりだから。
    """
    code = (
        "import sys; sys.path.insert(0, r'%s');"
        "from jarvis import tools;"
        "names = {t['function']['name'] for t in tools.TOOLS};"
        "assert 'calculate' in names, names;"
        "assert 'calculate' in tools.TOOL_IMPLS;"
        "assert 'calculate' in tools.READ_ONLY_TOOLS;"
        "print(tools.call_tool('calculate', {'expression': '2980 * 0.7'}))"
    ) % REPO
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**__import__("os").environ, "JARVIS_CALC_TOOL": "1", "PYTHONIOENCODING": "utf-8"},
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    assert "2086" in proc.stdout, proc.stdout
