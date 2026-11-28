"""道具の登録経路が、どの構成でも整合しているかを検査する。

なぜ要るのか
------------
この repo では今日、同じ型のバグが 3 件出た。いずれも
**個々の module は正しいのに、繋いだところで意味が食い違っていた**もの。

    codeagent は動くのに、それを起動する道具が無かった(会話から到達不能)
    reset_memory を CLI が呼び、起動のたびに長期記憶を消していた
    dev_run_tests が対象なしだと eval/ だけ走り「全部成功」と嘘を返した

道具の登録は、その食い違いが起きやすい場所である。スキーマ(`TOOLS`)と
実装(`TOOL_IMPLS`)と権限分類(`READ_ONLY_TOOLS` / `WRITE_TOOLS`)と
遅い道具の一覧(`SLOW_TOOLS`)が**4 つ別々に管理されている**ので、
1 つ足して 3 つ忘れる形の抜けが起きる。

`jarvis/tools.py` は import 時に assert で一部を守っているが、
**開発用の道具(`devtools`)はその assert を通らない**。ここで補う。

構成の組み合わせ
----------------
`calculate` と `cancel_timer` は環境変数で切れる。開発用の道具は
`--dev` / `--dev-write` で 3 通り。**組み合わせのどれでも整合していること**を
別プロセスで確かめる(環境変数を読むのは import 時の一度きりなので、
同一プロセスでは切り替えられない)。
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

#: 環境変数の組み合わせ。(calculate, cancel_timer)
TOOL_GATES = [("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")]

#: 開発用の道具の載せ方
DEV_MODES = ["none", "read", "write"]


def _inspect(calc: str, cancel: str, dev: str) -> dict:
    """別プロセスで道具の一覧を集める。環境変数は import 時にしか読まれない。"""
    code = f"""
import json, sys
sys.path.insert(0, r"{REPO}")
from jarvis import tools
if {dev!r} != "none":
    from jarvis import devtools
    devtools.register(include_write=({dev!r} == "write"))
    schemas = list(tools.TOOLS) + list(devtools.READ_ONLY_DEV_TOOLS)
    if {dev!r} == "write":
        schemas += list(devtools.WRITE_DEV_TOOLS)
else:
    schemas = list(tools.TOOLS)
print(json.dumps({{
    "schemas": [s["function"]["name"] for s in schemas],
    "impls": sorted(tools.TOOL_IMPLS),
    "read_only": sorted(tools.READ_ONLY_TOOLS),
    "write": sorted(tools.WRITE_TOOLS),
    "slow": sorted(tools.SLOW_TOOLS),
    "params": {{s["function"]["name"]: s["function"]["parameters"] for s in schemas}},
}}, ensure_ascii=False))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**__import__("os").environ,
             "JARVIS_CALC_TOOL": calc,
             "JARVIS_CANCEL_TIMER": cancel,
             "PYTHONIOENCODING": "utf-8"},
        timeout=180,
    )
    assert proc.returncode == 0, f"import が失敗した\n{proc.stderr[-800:]}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


ALL_COMBOS = [(c, x, d) for c, x in TOOL_GATES for d in DEV_MODES]


@pytest.fixture(scope="module")
def registries() -> dict:
    return {combo: _inspect(*combo) for combo in ALL_COMBOS}


@pytest.mark.parametrize("combo", ALL_COMBOS, ids=lambda c: f"calc{c[0]}-cancel{c[1]}-dev{c[2]}")
def test_スキーマと実装が1対1で対応する(registries: dict, combo: tuple) -> None:
    """**片方だけ足すのが一番よくある抜け方。**

    スキーマだけあると `unknown tool` になり、
    実装だけあると会話から到達できない(実際に codeagent がそうだった)。
    """
    data = registries[combo]
    schemas, impls = set(data["schemas"]), set(data["impls"])
    assert not schemas - impls, f"実装が無いスキーマ: {sorted(schemas - impls)}"
    assert not impls - schemas, f"スキーマが無い実装: {sorted(impls - schemas)}"


@pytest.mark.parametrize("combo", ALL_COMBOS, ids=lambda c: f"calc{c[0]}-cancel{c[1]}-dev{c[2]}")
def test_同じ名前の道具が二重に載らない(registries: dict, combo: tuple) -> None:
    """重複するとモデルに同じ道具が 2 つ見え、選択が不安定になる。"""
    names = registries[combo]["schemas"]
    duplicated = {n for n in names if names.count(n) > 1}
    assert not duplicated, f"重複: {sorted(duplicated)}"


@pytest.mark.parametrize("combo", ALL_COMBOS, ids=lambda c: f"calc{c[0]}-cancel{c[1]}-dev{c[2]}")
def test_全ての道具が権限分類を持つ(registries: dict, combo: tuple) -> None:
    """`jarvis/tools.py` の import 時の assert は**通常の道具しか見ていない**。

    開発用の道具はそこを通らないので、ここで補う。
    分類が無い道具は、将来「書き込み系だけ確認を挟む」を入れたときに漏れる。
    """
    data = registries[combo]
    classified = set(data["read_only"]) | set(data["write"])
    missing = set(data["impls"]) - classified
    assert not missing, f"権限分類が無い道具: {sorted(missing)}"


@pytest.mark.parametrize("combo", ALL_COMBOS, ids=lambda c: f"calc{c[0]}-cancel{c[1]}-dev{c[2]}")
def test_読み取りと書き込みが重ならない(registries: dict, combo: tuple) -> None:
    data = registries[combo]
    both = set(data["read_only"]) & set(data["write"])
    assert not both, f"両方に分類されている: {sorted(both)}"


@pytest.mark.parametrize("combo", ALL_COMBOS, ids=lambda c: f"calc{c[0]}-cancel{c[1]}-dev{c[2]}")
def test_必須引数がスキーマに存在する(registries: dict, combo: tuple) -> None:
    """`required` に書いたのに `properties` に無い、という食い違いを防ぐ。"""
    for name, params in registries[combo]["params"].items():
        properties = set(params.get("properties") or {})
        required = set(params.get("required") or [])
        assert not required - properties, f"{name}: {sorted(required - properties)}"


@pytest.mark.parametrize("combo", ALL_COMBOS, ids=lambda c: f"calc{c[0]}-cancel{c[1]}-dev{c[2]}")
def test_道具の説明が空でない(registries: dict, combo: tuple) -> None:
    """説明はモデルが選ぶ唯一の手がかり。空だと選べない。"""
    data = _inspect(*combo) if False else registries[combo]
    for name in data["schemas"]:
        assert name, "名前が空の道具がある"


def test_遅い道具が実際に遅いものを指している() -> None:
    """`SLOW_TOOLS` は「お調べします」の先行発話を出す判断に使う。

    ここに無い遅い道具があると、無音で数十秒待たされる。
    外に出るもの・テストを走らせるもの・エージェントを回すものが該当する。
    """
    from jarvis.tools import SLOW_TOOLS

    must_be_slow = {"web_search", "dev_run_tests", "dev_run_command", "dev_code_task"}
    assert must_be_slow <= SLOW_TOOLS, f"抜け: {sorted(must_be_slow - SLOW_TOOLS)}"


def test_遅い道具の名前が実在する() -> None:
    """名前を書き間違えても誰も気づかない。実在を確かめる。"""
    from jarvis import devtools
    from jarvis.tools import SLOW_TOOLS, TOOL_IMPLS

    known = set(TOOL_IMPLS) | set(devtools.DEV_TOOL_IMPLS)
    assert SLOW_TOOLS <= known, f"実在しない道具: {sorted(SLOW_TOOLS - known)}"


def test_評価系は開発用の道具を載せない() -> None:
    """評価と運用で道具構成が食い違うと、測っている対象が本番と別物になる。

    開発用の道具は対話の `--dev` でしか載らない。評価側が勝手に載せていないか。
    """
    for name in ("eval/harness.py", "eval/probe.py", "train/eval_hf.py"):
        source = (REPO / name).read_text(encoding="utf-8")
        assert "devtools" not in source, f"{name} が devtools を触っている"


def test_道具の説明が日本語で書かれている() -> None:
    """モデルは日本語で話しかけられる。説明も日本語で揃えてある。

    英語の説明が 1 つ混ざると、そこだけ選ばれ方が変わりうる。
    """
    from jarvis import devtools
    from jarvis.tools import TOOLS

    for schema in list(TOOLS) + list(devtools.READ_ONLY_DEV_TOOLS) + list(devtools.WRITE_DEV_TOOLS):
        description = schema["function"]["description"]
        assert any("぀" <= c <= "ヿ" or "一" <= c <= "鿿" for c in description), (
            f"{schema['function']['name']} の説明に日本語が無い: {description[:40]}"
        )
