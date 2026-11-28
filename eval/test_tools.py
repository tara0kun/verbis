"""tool calling の回帰テスト。

B0 の実測(docs/b0-findings.md 4 節)で、音声前提の厳格なスタイル指示が tool calling を
1/3 まで抑制することが分かっている。つまり人格を強めるほどツールが死ぬ関係にあるので、
人格側を触ったら必ずここを回して劣化を検知する。

検証は 4 段。
  (a) 呼ぶべき場面で正しい関数を選ぶ            … ケース単位・厳格(B0 実測 14/14)
  (b) 呼ぶべきでない場面で呼ばない(誤起動)      … 率で判定(B0 実測 9〜11/56)
  (c) 引数が schema として妥当                  … ケース単位・厳格
  (d) tool 結果を受けた「後」の応答が壊れない    … 構造は厳格、文数は率  ← 最重要

(d) を見ないと、関数選択だけ正しくて最終応答が壊れている劣化を丸ごと見逃す。
音声アシスタントとして user に届くのは (d) の文字列だけなので、ここが本番の合否になる。

(b) だけ率で見るのは、同じ発話でも直前のリクエスト履歴で発火が変わる実測があるため
(詳細は test_b_false_tool_call_rate の docstring)。
"""

from __future__ import annotations

import inspect
import re
from typing import Any

import pytest
from test_style import GAP_VIOLATION_PREFIXES, HARD_VIOLATION_PREFIXES

# jarvis/tools.py が未実装のうちは、この module ごと skip する。
jarvis_tools = pytest.importorskip("jarvis.tools", reason="jarvis/tools.py が未実装")

TOOLS: list[dict[str, Any]] = jarvis_tools.TOOLS
TOOL_IMPLS: dict[str, Any] = jarvis_tools.TOOL_IMPLS

_JAPANESE = re.compile(r"[ぁ-んァ-ヶ一-龥]")


def _tool_names() -> list[str]:
    return [t["function"]["name"] for t in TOOLS]


# --------------------------------------------------------------------------
# offline: Ollama 不要。schema と実装の対応だけを見る。
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tool", TOOLS, ids=_tool_names())
def test_tool_schema_shape(tool: dict[str, Any]) -> None:
    """Ollama の tools 引数にそのまま渡せる形になっているか。"""
    assert tool.get("type") == "function"
    fn = tool.get("function")
    assert isinstance(fn, dict)
    assert isinstance(fn.get("name"), str) and fn["name"]
    assert isinstance(fn.get("description"), str) and fn["description"]

    params = fn.get("parameters")
    assert isinstance(params, dict)
    assert params.get("type") == "object"
    properties = params.get("properties")
    assert isinstance(properties, dict)
    assert set(params.get("required") or []) <= set(properties)
    for key, prop in properties.items():
        assert isinstance(prop, dict), key
        assert prop.get("type"), f"{key} に type が無い"
        assert prop.get("description"), f"{key} に description が無い"


@pytest.mark.parametrize("tool", TOOLS, ids=_tool_names())
def test_tool_description_is_japanese(tool: dict[str, Any]) -> None:
    """description は日本語で書く。

    好みではなく実測結果。think=False では tool description が英語だと発火率が
    日本語 3/3 に対し 1/3 まで落ちた(docs/b0-findings.md 4 節)。
    """
    assert _JAPANESE.search(tool["function"]["description"]), "description が日本語でない"


def test_tool_names_are_unique() -> None:
    names = _tool_names()
    assert len(names) == len(set(names)), f"関数名が重複している: {names}"


def test_impls_cover_every_tool() -> None:
    """TOOLS と TOOL_IMPLS が 1 対 1 で対応しているか。

    ずれると「モデルは呼べるのに実装が無い」「実装はあるのにモデルに見えない」が起きる。
    """
    assert set(TOOL_IMPLS) == set(_tool_names())
    for name, impl in TOOL_IMPLS.items():
        assert callable(impl), f"{name} が callable でない"


@pytest.mark.parametrize("tool", TOOLS, ids=_tool_names())
def test_impl_signature_matches_schema(tool: dict[str, Any]) -> None:
    """schema の properties と実装の引数名が一致しているか。

    モデルは schema の名前で引数を返すので、実装側の名前がずれると
    TypeError で round-trip が丸ごと死ぬ。
    """
    fn = tool["function"]
    impl = TOOL_IMPLS[fn["name"]]
    try:
        sig = inspect.signature(impl)
    except (TypeError, ValueError):
        pytest.skip(f"{fn['name']} のシグネチャを取得できない")

    accepts_kwargs = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
    declared = set(fn["parameters"].get("properties") or {})
    required = set(fn["parameters"].get("required") or [])
    variadic = (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    params = {n: p for n, p in sig.parameters.items() if p.kind not in variadic}

    if not accepts_kwargs:
        missing = declared - set(params)
        assert not missing, f"schema にあるが実装が受け取らない: {missing}"
    missing_default = {n for n, p in params.items() if p.default is p.empty}
    undeclared = missing_default - declared
    assert not undeclared, f"実装が要求するが schema に無い: {undeclared}"
    assert required <= set(params) or accepts_kwargs


@pytest.mark.parametrize("tool", TOOLS, ids=_tool_names())
def test_impl_returns_str(tool: dict[str, Any]) -> None:
    """戻り値は文字列。そのまま messages の tool content に入るため。"""
    impl = TOOL_IMPLS[tool["function"]["name"]]
    annotation = inspect.signature(impl).return_annotation
    if annotation is inspect.Signature.empty:
        pytest.skip("戻り値の型注釈が無い")
    assert annotation in (str, "str"), f"戻り値注釈が str でない: {annotation}"


def test_validate_tool_args_catches_broken_arguments() -> None:
    """引数バリデータ自体の検査。STT 崩れを実行前に弾けることを担保する。"""
    harness = pytest.importorskip("harness", reason="jarvis パッケージが未実装")
    schema = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "指定した場所の天気を取得する",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string", "description": "場所"}},
                    "required": ["location"],
                },
            },
        }
    ]
    assert harness.validate_tool_args("get_weather", {"location": "東京"}, schema) == []
    assert harness.validate_tool_args("get_weather", {}, schema)
    assert harness.validate_tool_args("get_weather", {"location": 5}, schema)
    assert harness.validate_tool_args("get_weather", {"location": "東京", "day": 1}, schema)
    assert harness.validate_tool_args("no_such_tool", {}, schema)


# --------------------------------------------------------------------------
# live: 実モデルを叩く。conftest の live_model が Ollama の生死を見て skip する。
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def harness_mod() -> Any:
    """harness の import。jarvis.client / persona が揃っていなければ skip。"""
    return pytest.importorskip("harness", reason="jarvis パッケージが未実装")


@pytest.fixture(scope="module")
def _row_cache() -> dict[str, dict[str, Any]]:
    return {}


@pytest.fixture(scope="module")
def run_row(harness_mod: Any, live_model: str, _row_cache: dict[str, dict[str, Any]]):
    """1 ケース 1 回だけ実行して結果を使い回す。

    (a)(c)(d) は同じ実行の別の側面を見ているだけなので、テストごとに叩くと
    同じ推論を 3 回するうえ、揺れた回によって判定がばらける。
    """

    def _run(case: dict[str, Any]) -> dict[str, Any]:
        if case["id"] not in _row_cache:
            _row_cache[case["id"]] = harness_mod.run_case(case, model=live_model)
        return _row_cache[case["id"]]

    return _run


@pytest.fixture(scope="module")
def negative_rows(run_row, golden_cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """ツールを呼んではいけないケース全件の実行結果。"""
    return [run_row(case) for case in golden_cases if not case["expect"]["tool"]]


@pytest.mark.live
def test_a_expected_tool_call_rate(
    request: pytest.FixtureRequest, run_row, golden_cases: list[dict[str, Any]]
) -> None:
    """(a) 呼ぶべき場面で期待どおりの関数を選ぶ。率で見る。

    test_b と同じ理由でケース単位にしていない。tool description を 1 箇所
    書き換えるだけで SYSTEM とスキーマを合わせたプレフィックス全体が変わり、
    無関係なケースの選択まで動く(docs/b0-findings.md 7 節)。
    個別ケースで縛ると、全体が改善した変更まで赤くなって判断を誤らせる。

    実例: recall_fact の description を締めて総合 46/70 → 50/70 に改善したとき、
    g039「今週末の天気は」だけが get_weather を呼ばず場所を聞き返すようになった。
    これを個別に直そうとして location の description に一文足したら、
    今度は全体が 50/70 → 48/70 に落ちた。個別ケースは追わない。

    下限は現状(14/15)から 1 件ぶんの余裕を引いた値。ここを下回ったら、
    ツール選択そのものが劣化したとみなして原因を追う。
    """
    positives = [case for case in golden_cases if case["expect"]["tool"]]
    rows = [(case, run_row(case)) for case in positives]

    errors = [row["error"] for _, row in rows if row["error"]]
    assert not errors, f"実行エラー: {errors}"

    missed = [
        f"{case['id']} {case['user']!r} -> {row['tool_called'] or 'なし'} "
        f"(期待 {case['expect']['tool']})"
        for case, row in rows
        if row["tool_called"] != case["expect"]["tool"]
    ]
    hit_rate = 1 - len(missed) / len(rows) if rows else 0.0
    floor = float(request.config.getoption("--expected-tool-floor", default=0.85))
    assert hit_rate >= floor, "期待どおりのツール選択 {}/{} = {:.0%} が下限 {:.0%} を下回った\n{}".format(
        len(rows) - len(missed), len(rows), hit_rate, floor, "\n".join(missed)
    )


@pytest.mark.live
def test_b_false_tool_call_rate(
    request: pytest.FixtureRequest, negative_rows: list[dict[str, Any]]
) -> None:
    """(b) 呼ぶべきでない場面で呼ばない。率で見る。

    誤起動は無駄な往復とレイテンシを生むうえ、tool 結果に引きずられて応答内容が壊れる。

    ケース単位ではなく率で判定しているのは実測に基づく。同じ発話でも直前の
    リクエスト履歴によって発火が変わる(g003「うわ、また寝坊した」は 70 件通し実行では
    呼ばず、単独実行では 3/3 で get_current_time を呼んだ。temperature 0、options 固定、
    原因は未確認)。ケースを固定すると再現しない失敗になるため、割合の悪化で見る。
    """
    limit = float(request.config.getoption("--max-false-tool-calls"))
    fired = [
        f"{r['id']}({r['category']}): {r['tool_called']} <- {r['user']}"
        for r in negative_rows
        if not r["error"] and r["tool_called"]
    ]
    rate = len(fired) / len(negative_rows) if negative_rows else 0.0
    assert rate <= limit, "ツール誤起動 {}/{} 件 = {:.0%} が上限 {:.0%} を超えた\n{}".format(
        len(fired), len(negative_rows), rate, limit, "\n".join(fired)
    )


@pytest.mark.live
def test_c_tool_arguments_are_valid(run_row, tool_case: dict[str, Any]) -> None:
    """(c) 返ってきた引数が schema として妥当。

    run_case は引数の問題を tool_error に記録したうえで実行まで進むので、
    ここでその記録が空であることを確認する。
    """
    row = run_row(tool_case)
    assert not row["error"], row["error"]
    assert not row["tool_error"], f"引数が不正: {row['tool_error']}"


@pytest.mark.live
def test_d_round_trip_completes(run_row, tool_case: dict[str, Any]) -> None:
    """(d-1) tool 結果を受けて、読み上げ可能な応答まで戻ってくる。

    このテストが最重要。関数選択だけ見ていると、tool 結果を渡した途端に
    生データをそのまま読み上げたり markdown を吐いたりする劣化を丸ごと見逃す。
    構造(2 ターン成立・非空)と致命的な記法混入は、素のモデルでも守れているので厳格に見る。

    ツールが呼ばれなかったケースは skip する。ここで見たいのは
    「tool 結果を受けた後の応答の質」であって、選択の当否は
    test_a_expected_tool_call_rate の担当。両方でここを見ると、
    選択が 1 件揺れただけで 2 つのテストが同時に赤くなり、
    どちらが本当の劣化なのか分からなくなる。
    """
    row = run_row(tool_case)
    assert not row["error"], row["error"]
    if row["turns"] != 2:
        pytest.skip(
            f"ツールが呼ばれず round-trip が発生しなかった "
            f"(選択の当否は test_a_expected_tool_call_rate が見る): {tool_case['user']!r}"
        )
    assert row["response"], "tool 結果を受けた後の応答が空"

    hard = [v for v in str(row["violations"]).split(" / ") if v.startswith(HARD_VIOLATION_PREFIXES)]
    assert not hard, f"round-trip 後に致命的な違反: {hard} / 応答={row['response'][:80]!r}"


@pytest.mark.live
def test_d_round_trip_style_gap(
    request: pytest.FixtureRequest, run_row, golden_cases: list[dict[str, Any]]
) -> None:
    """(d-2) tool 結果を受けた後も 1〜3 文に収まっているか、率で見る。

    B0 実測は 2/14。tool 結果を渡すと素のモデルは説明を足したがるので、
    round-trip 後のほうが文数を破りやすい。ここは LoRA で詰める対象。
    """
    limit = float(request.config.getoption("--max-style-gap"))
    rows = [run_row(c) for c in golden_cases if c["expect"]["tool"]]
    over = [
        f"{r['id']}: {v} -> {r['response'][:60]!r}"
        for r in rows
        if not r["error"]
        for v in str(r["violations"]).split(" / ")
        if v.startswith(GAP_VIOLATION_PREFIXES)
    ]
    rate = len(over) / len(rows) if rows else 0.0
    assert rate <= limit, "round-trip 後のスタイル未達 {}/{} = {:.0%} が上限 {:.0%} を超えた\n{}".format(
        len(over), len(rows), rate, limit, "\n".join(over)
    )
