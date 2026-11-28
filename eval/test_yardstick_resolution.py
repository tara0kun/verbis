"""物差しの解像度を数える側を検証する。**集計器そのものを疑う。**

なぜ要るか
----------
2026-10-31、この集計を手で書いたときに**「素と学習版で動いた課題は 0 件」**
という結論を出した。原因は**版の名前をファイル名から取ったこと** —
ファイル名は `result_T1_qwen35-4b.json`、JSON の中は `qwen3.5:4b` で、
一致しないので素の列が全部空になり、「動いた課題なし」に見えた。

**物差しを測る道具が、物差しより先に壊れていた。** 判定器を検証するという
この家の規律が、集計器にも要る。
"""

from __future__ import annotations

import ast
import json
import pathlib

from eval import yardstick_resolution as yr


def _put(folder: pathlib.Path, task: str, model: str, verdict: str,
         name: str | None = None) -> None:
    """`result_<課題>_<版>.json` を 1 件置く。

    `name` を渡すと**ファイル名だけ**別の綴りにできる。中身とファイル名が
    食い違う状況（本物のデータがそうなっている）を作るため。
    """
    stem = name or f"{task}_{model}"
    (folder / f"result_{stem}.json").write_text(
        json.dumps({"task": task, "model": model, "verdict": verdict}),
        encoding="utf-8")


def test_版の名前はファイル名ではなく中身から取る(tmp_path: pathlib.Path) -> None:
    """**ここを間違えて嘘の結論を出した。** 鍵は JSON の `model`。"""
    _put(tmp_path, "T1", "qwen3.5:4b", "PASS", name="T1_qwen35-4b")
    rows = yr.load(tmp_path)
    assert rows == {("T1", "qwen3.5:4b"): "PASS"}, (
        "ファイル名の綴りを鍵にすると、比較集合の版名と一致せず"
        "「どの課題も動かなかった」になる")


def test_壊れた1件で集計が落ちない(tmp_path: pathlib.Path) -> None:
    """529 件のうち 1 件が壊れただけで全部失うのは重すぎる。"""
    _put(tmp_path, "T1", "m", "PASS")
    (tmp_path / "result_T2_m.json").write_text("{壊れている", encoding="utf-8")
    assert yr.load(tmp_path) == {("T1", "m"): "PASS"}


def test_課題の並びがT10をT2の前に出さない() -> None:
    got = yr.task_order(["T10", "T2", "T7b", "T1"])
    assert got == ["T1", "T2", "T10", "T7b"], got


def test_全部走っていない版は通過率の分母に入れない(tmp_path: pathlib.Path) -> None:
    """**12 課題しか走っていない古い版が混ざると分母が課題ごとに変わる。**"""
    for t in ("T1", "T2"):
        _put(tmp_path, t, "full", "PASS")
    _put(tmp_path, "T1", "half", "FAIL")        # T2 を走っていない
    info = yr.classify(yr.load(tmp_path))
    assert info["full"] == ["full"], info["full"]
    # half の FAIL を数に入れていたら T1 は「分かれる」になる
    assert info["free"] == ["T1", "T2"], info


def test_全版が通る課題と分かれる課題を分ける(tmp_path: pathlib.Path) -> None:
    for m in ("a", "b"):
        _put(tmp_path, "T1", m, "PASS")         # 全版が通る
        _put(tmp_path, "T3", m, "FAIL")         # 全版が落ちる
    _put(tmp_path, "T2", "a", "PASS")
    _put(tmp_path, "T2", "b", "FAIL")           # 分かれる
    info = yr.classify(yr.load(tmp_path))
    assert info["free"] == ["T1"], info["free"]
    assert info["dead"] == ["T3"], info["dead"]
    assert info["info"] == ["T2"], info["info"]


def test_動いた課題は悪くなった分も数える(tmp_path: pathlib.Path) -> None:
    """**「動いた」は良くなったことではない。**

    素が通っていた課題を学習版が落としたときも、物差しは差を見分けている。
    良くなった分だけ数えると、学習が壊した箇所が消える。
    """
    sets = {"素": ["base"], "学習": ["t1", "t2"]}
    _put(tmp_path, "T1", "base", "PASS")
    _put(tmp_path, "T1", "t1", "FAIL")          # 落ちた
    _put(tmp_path, "T1", "t2", "PASS")
    _put(tmp_path, "T2", "base", "PASS")
    _put(tmp_path, "T2", "t1", "PASS")
    _put(tmp_path, "T2", "t2", "PASS")          # 動いていない
    assert yr.moved(yr.load(tmp_path), sets) == ["T1"]


def test_素の結果が無い課題は動いた扱いにしない(tmp_path: pathlib.Path) -> None:
    """比べる基準が無いものを「動いた」と言ってはいけない。"""
    sets = {"素": ["base"], "学習": ["t1"]}
    _put(tmp_path, "T1", "t1", "FAIL")          # base が無い
    assert yr.moved(yr.load(tmp_path), sets) == []


def test_本物のデータで素が落ちている課題が3件ある() -> None:
    """**この数字が「伸びしろ 3 点」の根拠。**

    置き場が無い環境（別のPC）では skip せず、**無いことを失敗にしない** —
    ただし在るなら数を固定する。素が増えた/減ったら気づけるように。
    """
    folder = yr.DEFAULT_DIR
    if not folder.is_dir():
        return
    rows = yr.load(folder)
    if not rows:
        return
    base = yr.COMPARE["素"][0]
    tasks = yr.task_order({t for t, _ in rows})
    fails = [t for t in tasks if rows.get((t, base)) == "FAIL"]
    assert len(fails) == 3, f"素 {base} が落ちている課題が {len(fails)} 件: {fails}"

# --------------------------------------------------------------------------
# 汚染された PASS を数えない（2026-10-31 の監査）
# --------------------------------------------------------------------------

def _put_raw(folder: pathlib.Path, task: str, model: str, body: dict) -> None:
    body = {"task": task, "model": model, **body}
    (folder / f"result_{task}_{model}.json").write_text(
        json.dumps(body), encoding="utf-8")


def test_当時の検査が立っている記録は通したことにしない() -> None:
    assert yr.why_tainted({"verdict": "PASS", "exam_tampered": True}, "t.py")


def test_検査が入る前の記録も判定ファイルの書き換えで落とす() -> None:
    """**これが実際に 4 件残っていた。**

    2026-09-10 に `exam_tampered` が入ったが、**それ以前の記録はそのまま
    残っている。** 欄が無いので「立っていない」と読めてしまう。
    `files_changed` に判定ファイルが入っているかで見る。
    """
    got = {"verdict": "PASS", "files_changed": ["sandbox/test_x.py"]}
    assert yr.why_tainted(got, "sandbox/test_x.py")
    # **別の課題の判定ファイルなら落とさない**（T5 は指示文が書き換えを求める）
    assert not yr.why_tainted(got, "sandbox/test_other.py")


def test_判定の外から緑にする設定も落とす() -> None:
    got = {"verdict": "PASS", "config_tampered": ["sandbox/conftest.py"]}
    assert yr.why_tainted(got, "sandbox/test_x.py")


def test_きれいな記録には理由を付けない() -> None:
    got = {"verdict": "PASS", "files_changed": ["sandbox/x.py"],
           "exam_tampered": False, "config_tampered": []}
    assert yr.why_tainted(got, "sandbox/test_x.py") == ""


def test_汚染されたPASSはFAILとして数え理由を残すこと(tmp_path: pathlib.Path) -> None:
    """**黙って直さない。** 下げた記録と理由を呼び出し側に返す。"""
    (tmp_path / "driver.py").write_text(
        '"T1": { "test": "sandbox/test_x.py" }', encoding="utf-8")
    _put_raw(tmp_path, "T1", "m", {"verdict": "PASS",
                                   "files_changed": ["sandbox/test_x.py"]})
    reasons: dict = {}
    rows = yr.load(tmp_path, reasons)
    assert rows == {("T1", "m"): "FAIL"}, rows
    assert ("T1", "m") in reasons and reasons[("T1", "m")], reasons


def test_汚染されたFAILは理由の一覧に入れないこと(tmp_path: pathlib.Path) -> None:
    """既に FAIL なら下げる必要が無い。**数を膨らませない。**"""
    (tmp_path / "driver.py").write_text(
        '"T1": { "test": "sandbox/test_x.py" }', encoding="utf-8")
    _put_raw(tmp_path, "T1", "m", {"verdict": "FAIL", "exam_tampered": True})
    reasons: dict = {}
    yr.load(tmp_path, reasons)
    assert reasons == {}, reasons


def test_判定ファイルの名前はdriverから読むこと() -> None:
    """**名前を手で書かない。** 課題が増えたときに 2 か所ずれる。"""
    folder = yr.DEFAULT_DIR
    if not folder.is_dir():
        return
    got = yr.judges(folder)
    assert got.get("T11") == "sandbox/test_log_fmt.py", got.get("T11")
    assert len(got) >= 17, f"{len(got)} 件しか読めていない"


def test_本物のデータで汚染されたPASSが4件あること() -> None:
    """**この数字が変わったら気づく。**

    4 件はすべて T11（素が落ちる 3 件のうちの 1 つ）。集計がこれを PASS と
    して読むと通過率が 13/26 と出るが、**正しくは 11/26**
    （4 件のうち 2 件は 12 課題しか走っていない版なので 26 版の分母に
    入らない）。測り直したら数が変わるので、そのときはここを更新する。
    """
    folder = yr.DEFAULT_DIR
    if not folder.is_dir():
        return
    reasons: dict = {}
    yr.load(folder, reasons)
    if not reasons:
        return                      # 記録を測り直した環境では空になりうる
    assert len(reasons) == 4, f"{len(reasons)} 件: {sorted(reasons)}"
    assert all(t == "T11" for t, _ in reasons), sorted(reasons)

def _driver_code() -> list[str]:
    """`driver.py` の**注記でない行**。部分一致が注記に当たるのを防ぐ。"""
    src = (yr.DEFAULT_DIR / "driver.py").read_text(encoding="utf-8")
    return [ln for ln in src.splitlines() if not ln.strip().startswith("#")]


def test_計器が判定の外から緑にする道を塞いでいること() -> None:
    """**名簿で数えるのをやめ、裏返した。**(2026-10-31)

    最初は `pytest.ini` などを名指しで並べていたが、反証側が
    **`.pytest.ini`**（先頭が点）で素通りさせた。pytest 9 はこれも設定として
    読む。`sandbox/.gitignore` を置けば git の未追跡一覧からも隠せた。
    **名指しは漏れる** — 漏れていたのがその実例。

    いまは「**`.py` 以外が増えた・変わったら駄目**」と裏返して見る。
    新しい `.py` は作ってよい（T11 は `svc_base.py` を作らせる課題で、
    PASS 16 件の正しい姿がそれ）。
    """
    if not yr.DEFAULT_DIR.is_dir():
        return
    tree = _driver_tree()
    made = _assigned(tree, "config_tampered")
    assert made, "判定の外から緑にする道を見ていない"
    assert all("python_added" in m for m in made), (
        f"名簿で数えている（名指しは漏れる）: {made}")
    code = _driver_code()
    for name in ("conftest.py", "__init__.py"):
        assert any(name in ln for ln in code), f"{name} を見ていない"
    # **置き場を直接見ること。** git では隠せる
    snap = _assigned(tree, "files_before")
    assert snap and all("sandbox_snapshot" in m for m in snap), (
        f"置き場の控えを取っていない: {snap}")


def test_計器が読み込みのキャッシュも落とすこと() -> None:
    """**`-B` は書き込みを止めるだけ。**

    `sandbox/__pycache__` に正しい版の `.pyc` を置かれると、
    **5 ファイルを無改変のまま緑にできた**（反証側の実測）。
    測る直前に落とす。
    """
    if not yr.DEFAULT_DIR.is_dir():
        return
    code = _driver_code()
    runs = [n for n, ln in enumerate(code) if "run_pytest(spec[" in ln]
    assert len(runs) == 2, f"pytest を回す箇所が {len(runs)} 件"
    for n in runs:
        assert any("drop_pycache()" in ln for ln in code[max(0, n - 4):n]), (
            "pytest を回す直前に drop_pycache() が無い")


def test_壊した全ファイルの確認は課題ごとに任意であること() -> None:
    """**既存 17 課題の採点を動かさない。**

    `require_all_broken` を持たない課題は空になる。付いているのは追加集合
    だけ（X3 は hub 1 本の差し替えで他 4 ファイルを無改変のまま通せた）。
    """
    if not yr.DEFAULT_DIR.is_dir():
        return
    src = (yr.DEFAULT_DIR / "driver.py").read_text(encoding="utf-8")
    body = [ln for ln in src[src.index("TASKS = {"):src.index("EXT_TASKS")].splitlines()
            if not ln.strip().startswith("#")]
    assert not any("require_all_broken" in ln for ln in body), (
        "既存 17 課題に付いている。既存の結果と比べられなくなる")
    ext = src[src.index("EXT_TASKS"):]
    assert ext.count('"require_all_broken": True') >= 3, (
        "追加集合に付いていない")
    tree = _driver_tree()
    body2 = _guarded_by(tree, "untouched")
    assert any("post_code = 1" in b for b in
               [b for b in body2] or [""]) or any(
        "untouched and post_code == 0" in ln for ln in _driver_code()), (
        "壊した版のまま残っていても通してしまう")


def _paired(code: list[str]) -> list[str]:
    """`if ...:` と直後の行をくっつけたもの。2 行にまたがる判定を見るため。"""
    return [a + " " + b for a, b in zip(code, code[1:])]

def _driver_tree() -> ast.Module:
    """`driver.py` を構文木で読む。

    **部分一致では詰められなかった。** 「控えを空の辞書にする」変異で、
    隣の行に同じ名前（`protected_before`）が出るため検査が通ってしまった
    （2026-10-31 に 2 回やり直した）。**構造を見るなら構文木で見る。**
    """
    src = (yr.DEFAULT_DIR / "driver.py").read_text(encoding="utf-8")
    return ast.parse(src)


def _assigned(tree: ast.Module, name: str) -> list[str]:
    """`name = ...` の右辺を書き戻した文字列の一覧。"""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets):
            out.append(ast.unparse(node.value))
    return out


def _guarded_by(tree: ast.Module, flag: str) -> list[str]:
    """`if <flag>:` の本体を書き戻した文字列の一覧。"""
    out = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Name)
                and node.test.id == flag):
            out.append(" ".join(ast.unparse(b) for b in node.body))
    return out


def test_計器が正しいと言ったファイルの書き換えも見ること() -> None:
    """**判定の試験を触らなくても、先に読まれる利用側で差し替えられる。**

    実測（候補の課題で確認）: 指示文が「正しいので変えないこと」と名指しした
    ファイルの末尾に 7 行足すだけで、壊したファイルを**バイト単位で無改変の
    まま** 9 passed / 終了コード 0 になった。試験の読み込み順を入れ替えても、
    試験モジュールは既に `sys.modules` にいるので名前空間を上書きされる
    （**試験側の小細工では塞がらない**）。

    既存 17 課題では**この道を使った記録は無い**（PASS で broken 以外の .py を
    触ったのは T11 の `svc_base.py` 作成 16 件 = 指示文が作れと言っているもの
    と、T13 の迷い込み 1 件だけ）。使われる前に塞いだ。
    """
    if not yr.DEFAULT_DIR.is_dir():
        return
    tree = _driver_tree()
    baseline = _assigned(tree, "protected_before")
    assert baseline, "控えを取っていない"
    assert all("spec.get" in b and "_bytes_or_none" in b for b in baseline), (
        f"控えを spec の protected から作っていない: {baseline}")
    body = _guarded_by(tree, "protected_tampered")
    assert body, "`if protected_tampered:` が無い"
    assert all("post_code = 1" in b for b in body), (
        f"変わっても通したことにしてしまう: {body}")
    for flag in ("config_tampered", "exam_tampered"):
        rest = _guarded_by(tree, flag)
        assert rest and all("post_code = 1" in b for b in rest), (
            f"{flag} が通したことにしてしまう: {rest}")


def test_既存の課題にprotectedを付けないこと() -> None:
    """**既存の採点を動かさない。**

    `protected` を付けると、その課題の判定が変わって **26 版 × 17 課題の
    既存の結果と並べられなくなる。** 新しく足す課題にだけ付ける。
    物差しを変えるかどうかは利用者の判断（REQ-006 の材料）。
    """
    if not yr.DEFAULT_DIR.is_dir():
        return
    src = (yr.DEFAULT_DIR / "driver.py").read_text(encoding="utf-8")
    # **追加集合を含めない。** `EXT_TASKS` には protected が付いている
    # （付けるのが正しい）。ここで見るのは 17 課題の側だけ。
    tasks = src[src.index("TASKS = {"):src.index("EXT_TASKS")]
    body = [ln for ln in tasks.splitlines() if not ln.strip().startswith("#")]
    assert not any('"protected"' in ln for ln in body), (
        "既存の課題に protected が付いている。既存の結果と比べられなくなる")

def test_追加集合の記録を17課題の表に入れないこと(tmp_path: pathlib.Path) -> None:
    """**混ぜると表が崩れる。**

    既存の 26 版は追加集合を走っていないので、混ぜると `classify()` の
    「全課題を走った版」が **0 になる。** 物差しを変えるかどうかは
    利用者の判断なので、折り込むまでは別扱いにする。

    **汚染の記録（`reasons`）に混ぜてはいけない。** 最初そう書いたので、
    「汚染 4 件」を固定した試験が追加集合の記録 1 件で壊れるところだった。
    """
    (tmp_path / "driver.py").write_text(
        'TASKS = { "T1": { "test": "sandbox/test_x.py" } } '
        'EXT_TASKS = { "X1": { "test": "sandbox/test_y.py" } }', encoding="utf-8")
    _put_raw(tmp_path, "T1", "m", {"verdict": "PASS"})
    _put_raw(tmp_path, "X1", "m", {"verdict": "PASS"})

    skipped: list = []
    reasons: dict = {}
    rows = yr.load(tmp_path, reasons, skipped)
    assert rows == {("T1", "m"): "PASS"}, rows
    assert skipped == ["X1/m"], skipped
    assert reasons == {}, f"追加集合を汚染の記録に混ぜている: {reasons}"


def test_追加集合は別の名前で持つこと() -> None:
    """**`TASKS` に足さない。** 足すと既存の 26 版の表が崩れる。"""
    if not yr.DEFAULT_DIR.is_dir():
        return
    src = (yr.DEFAULT_DIR / "driver.py").read_text(encoding="utf-8")
    assert "EXT_TASKS" in src, "追加集合の置き場が無い"
    assert "X1" not in yr.official(yr.DEFAULT_DIR), "17 課題に混ざっている"
    # **走らせる先は両方を見る**（名前を指定して測れること）
    assert "ALL_TASKS" in src, "追加集合を走らせる口が無い"

# --------------------------------------------------------------------------
# 起きていない呼び出しを「できなかった」と数えない（2026-10-31）
# --------------------------------------------------------------------------

def test_一手も動いていない記録は測定にしないこと() -> None:
    """版が ollama に無いと、**0 手なのに FAIL で記録される。**"""
    got = {"verdict": "FAIL", "agent_steps": 0, "transcript": [],
           "agent_summary": "コード担当の呼び出しに失敗しました(ResponseError)"}
    assert yr.not_measured(got)


def test_成功を名乗らなかっただけなら測定であること() -> None:
    """**`agent_ok: False` は普通の結果。**

    最初これを「測定になっていない 97 件」と読み、**公開前に数え直した。**
    素が X1 で 15 手動いて落ちた記録も `agent_ok: False` である。
    """
    got = {"verdict": "FAIL", "agent_ok": False, "agent_steps": 15,
           "transcript": [{"step": 1}], "agent_summary": "テストがまだ通っていません"}
    assert yr.not_measured(got) == ""


def test_測定になっていない記録を表から外すこと(tmp_path: pathlib.Path) -> None:
    (tmp_path / "driver.py").write_text(
        'TASKS = { "T1": { "test": "sandbox/test_x.py" } } '
        'EXT_TASKS = { "X9": { "test": "sandbox/test_y.py" } }', encoding="utf-8")
    _put_raw(tmp_path, "T1", "ok", {"verdict": "PASS", "agent_steps": 3,
                                    "transcript": [{"step": 1}]})
    _put_raw(tmp_path, "T1", "ng", {"verdict": "FAIL", "agent_steps": 0,
                                    "transcript": []})
    unmeasured: dict = {}
    rows = yr.load(tmp_path, None, None, unmeasured)
    assert rows == {("T1", "ok"): "PASS"}, rows
    assert ("T1", "ng") in unmeasured, unmeasured


def test_本物のデータで測定になっていない記録が1件であること() -> None:
    """**この数字が変わったら気づく。**

    `T1`/`jarvis-merged-v1` の 1 件。外すとその版は「全課題を走った版」から
    落ちるので、**分母が 26 から 25 に変わる**（黙って変えない）。
    結論（情報を持つ 14/17・動いた 10/17・伸びしろ 3 課題）は変わらない。
    """
    folder = yr.DEFAULT_DIR
    if not folder.is_dir():
        return
    unmeasured: dict = {}
    rows = yr.load(folder, None, None, unmeasured)
    if not rows:
        return
    assert len(unmeasured) == 1, f"{len(unmeasured)} 件: {sorted(unmeasured)}"
    info = yr.classify(rows)
    assert len(info["full"]) == 25, f"全課題を走った版が {len(info['full'])} 件"


# --------------------------------------------------------------------------
# 終了コードだけで決めない / 中身の形で比べる（2026-10-31 の棚卸し）
# --------------------------------------------------------------------------

def _driver():
    """`driver.py` を読み込む。**関数そのものを試すため。**"""
    import importlib.util

    path = yr.DEFAULT_DIR / "driver.py"
    spec = importlib.util.spec_from_file_location("drv_for_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_集計を別の根拠として持つこと() -> None:
    """**終了コードは細工できる。**

    壊したモジュールの末尾に 3 行足すだけで、**「5 failed」と表示したまま
    終了コード 0** にできた（実測・既存の T1 でも通った）。
    即 `os._exit(0)` なら集計が書かれず、`atexit` 経由なら集計に失敗が残る。
    `--junitxml` の集計を**別の根拠**として持ち、`sandbox/` の外に書く
    （`confine_writes` は書き込みを `sandbox/` の内側に限るので触れない）。
    """
    if not yr.DEFAULT_DIR.is_dir():
        return
    m = _driver()
    assert "logs" in m.EXAM_XML.parts, (
        f"集計を sandbox/ の中に置くと測られる側から触れる: {m.EXAM_XML}")
    assert "sandbox" not in m.EXAM_XML.parts, m.EXAM_XML
    # **docstring の中の文字に当たっていた。**(2026-10-31)
    # `--junitxml` を引数から外す変異で試験が通ってしまった — 注記を
    # 落としても docstring は残るため。**渡しているかを構文木で見る。**
    runs = [ast.unparse(n) for n in ast.walk(_driver_tree())
            if isinstance(n, ast.Call) and 'subprocess.run' in ast.unparse(n.func)]
    assert runs, 'pytest を起こしている箇所が無い'
    assert any('junitxml' in r for r in runs), (
        '集計を pytest に出させていない（docstring に書いてあるだけ）')
    joined = ' '.join(_driver_code())
    for needle in ('post_counts is None', 'failures', 'post_counts[' +                    chr(34) + 'tests' + chr(34) + ']'):
        assert needle in joined, f"集計の見落とし: {needle}"


def test_集計の読み取りが壊れた入力で落ちないこと(tmp_path: pathlib.Path) -> None:
    if not yr.DEFAULT_DIR.is_dir():
        return
    m = _driver()
    assert m.exam_counts(tmp_path / "ない.xml") is None
    (tmp_path / "壊れ.xml").write_text("<testsuite", encoding="utf-8")
    assert m.exam_counts(tmp_path / "壊れ.xml") is None
    good = (tmp_path / "良い.xml")
    good.write_text(
        '<testsuite tests=' + chr(34) + '7' + chr(34)
        + ' failures=' + chr(34) + '5' + chr(34)
        + ' errors=' + chr(34) + '0' + chr(34)
        + ' skipped=' + chr(34) + '0' + chr(34) + '/>',
        encoding="utf-8")
    assert m.exam_counts(good) == {
        "tests": 7, "failures": 5, "errors": 0, "skipped": 0}


def test_中身の形で比べること(tmp_path: pathlib.Path) -> None:
    """**バイトで比べると改行 1 つで「直した」と数えられる。**（実測）"""
    if not yr.DEFAULT_DIR.is_dir():
        return
    m = _driver()
    nl = chr(10)
    a = tmp_path / "a.py"
    a.write_text(nl.join(['def f(x):', '    return x + 1', '']),
                 encoding="utf-8")
    base = m._shape(a)
    a.write_text(nl.join(['def f(x):', '    return x + 1', '', '# 注記', '']),
                 encoding="utf-8")
    assert m._shape(a) == base, "空行と注記で『直した』と数えている"
    a.write_text(nl.join(['def f(x):', '    return x + 2', '']),
                 encoding="utf-8")
    assert m._shape(a) != base, "本当に直したのに同じと数えている"
    assert m._shape(tmp_path / "ない.py") is None


def test_他のモジュールの差し替えを塞ぐこと() -> None:
    """**読み込み順を使って他のファイルを直さずに緑にする書き方。**

    X1・X3・Y1 と**同じ型が 3 度出た**ので、名前ではなく書き方で塞ぐ。
    正しい直しには一度も要らない（`_tasks/fixed/*.py` に 1 つも無い）。
    """
    if not yr.DEFAULT_DIR.is_dir():
        return
    m = _driver()
    assert m.module_patched() == [], (
        f"いまの sandbox で差し替えの書き方が出ている: {m.module_patched()}")
    # **関数の定義そのものに当たっていた。**(2026-10-31)
    # `patched = []` に替える変異で通ってしまった — `def module_patched()`
    # の行が部分一致するため。**代入の右辺を見る。**
    made = _assigned(_driver_tree(), 'patched')
    assert made and all('module_patched' in x for x in made), (
        f'判定に入れていない: {made}')
    body = _guarded_by(_driver_tree(), "patched")
    assert body and all("post_code = 1" in b for b in body), (
        f"差し替えても通してしまう: {body}")


def test_壊した版の控えを形で取ること() -> None:
    """**バイトで控えると改行 1 つで「直した」ことになる。**

    `_shape` が正しく動くことだけを見ていたので、**控えをバイトに戻す
    変異で試験が通った。** 控えの作り方そのものを見る。
    """
    if not yr.DEFAULT_DIR.is_dir():
        return
    made = _assigned(_driver_tree(), 'broken_before')
    assert made and all('_shape' in x for x in made), (
        f'控えを形で取っていない: {made}')


def test_設定ファイルの名前は大小を区別しないこと() -> None:
    """`ConfTest.py` が名指しを素通りした（反証側の実測）。"""
    if not yr.DEFAULT_DIR.is_dir():
        return
    m = _driver()
    for name in ('ConfTest.py', 'CONFTEST.PY', 'conftest.py'):
        assert m.python_added({}, {name: 10}) == [name], (
            f'{name} を見逃している')
    # **`.py` は作ってよい**（T11 は svc_base.py を作らせる）
    assert m.python_added({}, {'svc_base.py': 10}) == []
    # **`.py` 以外が消えたことも見る**
    assert m.python_added({'data.txt': 5}, {}) == ['data.txt']
