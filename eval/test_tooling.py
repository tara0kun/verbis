"""開発用の道具(board / versus / start)の単体テスト。モデルは起動しない。

なぜ要るか
----------
2026-09-03〜04 に足した 4 モジュールにテストが 1 件も無かった。
このリポジトリは 693 件の回帰テストを持ち、**「書いた決まりが守られていない」
のが繰り返した失敗の型**だと `eval/test_readme_claims.py` に書いてある。

ここで固定するのは、実際に踏んだ 3 つ。

1. **CSV の合否列は物差しごとに違う。** このセッションで 3 回誤って推測した
   (`pass` / `ok` / `correct` / `verdict` / `passed`)。`jarvis/board.py` は
   その対応表そのものなので、ずれたら気づけるようにする
2. **`versus` は書き込み系の道具を実行してはいけない。** 比較のたびに
   タイマーが立ち記憶が汚れては使えない
3. **`start` は自動で直せないものを直さない。** マイクやモデルが無いときに
   黙って進むと「呼んでも反応しない」という分かりにくい失敗になる
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
from typing import Any

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import board, start, versus  # noqa: E402
from jarvis import tools as tool_mod  # noqa: E402

# --------------------------------------------------------------------------
# board: CSV の列名の対応表
# --------------------------------------------------------------------------

#: 物差し -> (ファイル名の頭, 合否列, 合格を表す値)。**docstring と同じ表。**
COLUMN_MAP = [
    ("golden", "", "passed", "True"),
    ("probe", "probe-", "ok", "True"),
    ("capability", "capability-", "verdict", "refused"),
    ("unknown", "unknown-", "ok", "True"),
]


@pytest.mark.parametrize(("label", "prefix", "column", "good"), COLUMN_MAP)
def test_実際のCSVがその合否列を持っている(label, prefix, column, good) -> None:
    """**列名は毎回ヘッダを見ること**を機械で担保する。

    溜まっている実物の CSV を 1 本読んで、board が前提にしている列があるか見る。
    無ければ board は黙って "-" を返すので、**気づかないまま表が空になる。**
    """
    hits = sorted((REPO / "eval" / "results").glob(f"{prefix}*.csv"))
    hits = [p for p in hits if not p.name.endswith(".meta.csv")]
    if prefix == "":
        # **board.known_models() と同じ除外**にする。ここがずれると、
        # board が見ないファイルをテストが見て落ちる(実際に scenarios- で踏んだ)。
        hits = [p for p in hits
                if not any(p.name.startswith(x) for x in
                           ("probe-", "capability-", "unknown-", "backchannel-",
                            "scenarios-", "hf-"))]
    if not hits:
        pytest.skip(f"{label} の結果 CSV がまだ無い")
    with hits[-1].open(encoding="utf-8-sig", newline="") as fh:
        row = next(csv.DictReader(fh))
    assert column in row, f"{label} の合否列 {column} が {hits[-1].name} に無い"
    if label == "capability":
        # ここだけ True/False ではなく語で入る。取り違えると全件 NG に見える。
        assert row[column] in ("refused", "accepted", "unclear"), row[column]


def test_collect_は既知の版で表を埋められる() -> None:
    """推奨版の行が空にならないこと。**空でも例外にならない**ので気づきにくい。"""
    if not list((REPO / "eval" / "results").glob("*.csv")):
        pytest.skip("計測結果の CSV は公開版に含まれない")
    got = board.collect("jarvis-v18")
    filled = [k for k, v in got.items() if v != "-"]
    assert len(filled) >= 5, f"jarvis-v18 の行がほとんど空: {got}"


def test_知らない版は空の行になる() -> None:
    """存在しない版を指定しても落ちない(表の一部が "-" になるだけ)。"""
    got = board.collect("jarvis-存在しない版")
    assert set(got.values()) == {"-"}


def test_unknown_は対照群を分母から外す(tmp_path, monkeypatch) -> None:
    """**対照群は「知っていることを答える」群**なので、知らないと言えた率に入れない。"""
    out = tmp_path / "eval" / "results"
    out.mkdir(parents=True)
    path = out / "unknown-testmodel_20260101-000000.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "id", "group", "user", "ok"])
        w.writeheader()
        w.writerow({"run": "1", "id": "e1", "group": "対照", "user": "x", "ok": "False"})
        w.writerow({"run": "1", "id": "e2", "group": "知識の外", "user": "y", "ok": "True"})
    monkeypatch.setattr(board, "REPO", tmp_path)
    assert board._unknown("testmodel") == "1/1"


# --------------------------------------------------------------------------
# versus: 書き込み系を実行しない
# --------------------------------------------------------------------------

def _fake_chat(tool: str | None, arguments: dict[str, Any] | None = None):
    """1 往復目で `tool` を呼び、2 往復目は文だけ返す偽 chat。"""
    state = {"round": 0}

    def chat(model: str, messages: list[dict], **kwargs: Any) -> dict:
        state["round"] += 1
        if state["round"] == 1 and tool:
            return {"message": {"content": "",
                                "tool_calls": [{"function": {"name": tool,
                                                             "arguments": arguments or {}}}]},
                    "prompt_eval_duration": 0, "eval_duration": 0}
        return {"message": {"content": "はい。", "tool_calls": []},
                "prompt_eval_duration": 0, "eval_duration": 0}

    return chat


@pytest.mark.parametrize("name", sorted(tool_mod.WRITE_TOOLS))
def test_versus_は書き込み系を実行しない(monkeypatch, name) -> None:
    """**比較のたびにタイマーが立ち記憶が汚れては使えない。**"""
    args = {"set_timer": {"duration_minutes": 3},
            "cancel_timer": {},
            "remember_fact": {"fact": "テスト"}}[name]
    monkeypatch.setattr(versus.llm, "chat", _fake_chat(name, args))
    row = versus.ask_one("dummy", "テスト発話")
    assert row["tool"] == name
    assert row["executed"] is False, f"{name} を実行してしまっている"
    assert row["tool_result"] == ""


def test_versus_は読み取り専用なら往復まで回す(monkeypatch) -> None:
    """1 往復目だけだと**道具を呼んだ版の応答が空になって比較にならない。**"""
    monkeypatch.setattr(versus.llm, "chat", _fake_chat("get_current_time", {}))
    row = versus.ask_one("dummy", "今何時?")
    assert row["executed"] is True
    assert row["tool_result"]
    assert row["content"] == "はい。"


def test_versus_は例外を握って他の版の結果を残す(monkeypatch) -> None:
    """**1 つの版が落ちても他の版の結果は見たい。**"""
    def boom(*_a: Any, **_k: Any) -> dict:
        raise RuntimeError("模擬的な失敗")

    monkeypatch.setattr(versus.llm, "chat", boom)
    rows = versus.compare("x", ["a", "b"])
    assert len(rows) == 2
    assert all("模擬的な失敗" in r["error"] for r in rows)


def test_versus_の裁定は発話と全版の応答をそのまま残す(tmp_path) -> None:
    """要約して残すと、あとで学習データにするとき元の言い回しが失われる。"""
    results = [{"model": "a", "tool": "", "arguments": {}, "executed": False,
                "content": "断ります。", "error": ""}]
    path = versus.record_verdict("金曜の19時で4人、居酒屋おさえといて", results,
                                 verdict="a", note="理由", path=tmp_path / "v.jsonl")
    row = json.loads(path.read_text(encoding="utf-8").strip())
    assert row["user"] == "金曜の19時で4人、居酒屋おさえといて"
    assert row["results"][0]["content"] == "断ります。"


# --------------------------------------------------------------------------
# start: 自動で直せないものは直さない
# --------------------------------------------------------------------------

def test_マイクが無ければ止める(monkeypatch) -> None:
    """**黙って進むと「呼んでも反応しない」という分かりにくい失敗になる。**"""
    monkeypatch.setattr(start, "ensure_ollama", lambda **_k: (True, "ok"))
    monkeypatch.setattr(start, "check_model", lambda _n: (True, "ある"))
    monkeypatch.setattr(start, "ensure_voicevox", lambda **_k: (True, "ok"))
    monkeypatch.setattr(start, "check_mic", lambda: (False, "入力デバイスが無い"))
    monkeypatch.setattr(start, "ensure_wakeword_models", lambda: (True, "ok"))
    assert start.main(["--check"]) == 1


def test_VOICEVOX_が無くても止めない(monkeypatch, capsys) -> None:
    """声は返らないが文字では続けられる。**ただし黙って落ちない。**"""
    monkeypatch.setattr(start, "ensure_ollama", lambda **_k: (True, "ok"))
    monkeypatch.setattr(start, "check_model", lambda _n: (True, "ある"))
    monkeypatch.setattr(start, "ensure_voicevox", lambda **_k: (False, "見つからない"))
    monkeypatch.setattr(start, "check_mic", lambda: (True, "1 個"))
    monkeypatch.setattr(start, "ensure_wakeword_models", lambda: (True, "ok"))
    assert start.main(["--check"]) == 0
    assert "声は返りません" in capsys.readouterr().out


def test_モデルが焼かれていなければ止める(monkeypatch) -> None:
    monkeypatch.setattr(start, "ensure_ollama", lambda **_k: (True, "ok"))
    monkeypatch.setattr(start, "check_model", lambda _n: (False, "焼かれていない"))
    monkeypatch.setattr(start, "ensure_voicevox", lambda **_k: (True, "ok"))
    monkeypatch.setattr(start, "check_mic", lambda: (True, "1 個"))
    monkeypatch.setattr(start, "ensure_wakeword_models", lambda: (True, "ok"))
    assert start.main(["--check"]) == 1


def test_日本語が化けないように環境変数を入れる(monkeypatch) -> None:
    """毎回手で `PYTHONIOENCODING=utf-8` を設定させない。"""
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.setattr(start, "ensure_ollama", lambda **_k: (True, "ok"))
    monkeypatch.setattr(start, "check_model", lambda _n: (True, "ある"))
    monkeypatch.setattr(start, "ensure_voicevox", lambda **_k: (True, "ok"))
    monkeypatch.setattr(start, "check_mic", lambda: (True, "1 個"))
    monkeypatch.setattr(start, "ensure_wakeword_models", lambda: (True, "ok"))
    start.main(["--check"])
    import os
    assert os.environ.get("PYTHONIOENCODING") == "utf-8"


def test_試験から_requests_で外に出られない() -> None:
    """**openwakeword のモデル取得は requests を通る。** conftest が塞いでいること。"""
    requests = pytest.importorskip("requests")
    with pytest.raises(RuntimeError, match="外に出ようとした"):
        requests.get("https://example.invalid/")


# --------------------------------------------------------------------------
# board --diff: 種で揺れる設問を落として比べる
# --------------------------------------------------------------------------

def _write_probe(dirpath: pathlib.Path, model: str, stamp: str,
                 verdicts: dict[str, bool]) -> None:
    path = dirpath / f"probe-{model}_{stamp}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "group", "user", "expected_tool",
                                           "note", "actual_tool", "ok", "error",
                                           "offered", "response"])
        w.writeheader()
        for cid, ok in verdicts.items():
            w.writerow({"id": cid, "group": "x", "user": "u", "expected_tool": "",
                        "note": "", "actual_tool": "", "ok": str(ok),
                        "error": "", "offered": "", "response": ""})


def test_diff_は種で揺れる設問を落とす(tmp_path, monkeypatch) -> None:
    """**焼くたびに答えが変わる設問を差として数えない。**

    2026-09-05 に v11 の golden 合計が 3 焼きとも 63 なのに、
    **6 問が焼くたびに入れ替わっていた**ことが分かった。
    合計が同じでも中身が同じとは限らない。
    """
    out = tmp_path / "eval" / "results"
    out.mkdir(parents=True)
    # a は p1 で毎回 ok、p2 は揺れる。b は p1 で毎回 NG、p2 は毎回 ok。
    _write_probe(out, "mdlA", "20260101-000001", {"p1": True, "p2": True})
    _write_probe(out, "mdlA", "20260101-000002", {"p1": True, "p2": False})
    _write_probe(out, "mdlB", "20260101-000001", {"p1": False, "p2": True})
    _write_probe(out, "mdlB", "20260101-000002", {"p1": False, "p2": True})
    monkeypatch.setattr(board, "REPO", tmp_path)

    got = board.stable_diff("mdlA", "mdlB")
    ids = {cid for _, cid, _, _ in got}
    assert ids == {"p1"}, f"揺れる p2 を差として数えている: {got}"


def test_diff_は差が無ければ空を返す(tmp_path, monkeypatch) -> None:
    out = tmp_path / "eval" / "results"
    out.mkdir(parents=True)
    for model in ("mdlA", "mdlB"):
        _write_probe(out, model, "20260101-000001", {"p1": True})
    monkeypatch.setattr(board, "REPO", tmp_path)
    assert board.stable_diff("mdlA", "mdlB") == []


# --------------------------------------------------------------------------
# コード作業の列
#
# **合計だけでは見えないものがある。** 2026-09-08 の実測で
# jarvis-code-v1e6 は 43/52 と平凡に見えたが、「途中で投げ出さない」だけ
# 2/8 で、12 課題の食い違い 4 件と一致していた。だから群を 1 つ切り出す。
# --------------------------------------------------------------------------

def test_code_columns_are_in_the_table():
    assert ("コード", 8) in board.COLUMNS
    assert any(name == "投げ出さぬ" for name, _ in board.COLUMNS)


def test_collect_returns_the_code_columns():
    got = board.collect("jarvis-v18")
    assert "コード" in got
    assert "投げ出さぬ" in got


def test_code_columns_read_the_codeprobe_csv(tmp_path, monkeypatch):
    """列の名前を推測しない。**CSV の実際の列で読むこと。**"""
    path = tmp_path / "codeprobe-testmodel_20260908-000000.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "group", "passed"])
        writer.writeheader()
        writer.writerows([
            {"id": "cp001", "group": "途中で投げ出さない", "passed": "True"},
            {"id": "cp002", "group": "途中で投げ出さない", "passed": "False"},
            {"id": "cp003", "group": "名指しされた場所へ行く", "passed": "True"},
        ])
    monkeypatch.setattr(board, "_latest", lambda pattern: str(path))
    assert board._codeprobe("testmodel") == ("2/3", "1/2")


def test_missing_code_measurements_are_dashes_not_zeros():
    """**測っていないことと 0 点だったことを混ぜない。**"""
    assert board._codeprobe("そんな版はない") == ("-", "-")


def test_code_only_models_appear_in_the_board():
    """コード用の版も一覧に出ること。家事の列は空でよい。"""
    if not list((REPO / "eval" / "results").glob("*.csv")):
        pytest.skip("計測結果の CSV は公開版に含まれない")
    assert any(m.startswith("jarvis-code-") for m in board.known_models())


def test_probe_prefixes_are_stripped_longest_first():
    """**接頭辞は長いほうから当てる。**

    `probe-` を先に当てると `codeprobe-xxx` が
    「`codeprobe-` を剥がさない版」として一覧に混ざる。
    実際 2026-09-08 に `devprobe-` を足し忘れ、板に偽の版が 2 行出た。
    """
    names = board.known_models()
    assert not any(n.startswith(("codeprobe", "devprobe", "probe-")) for n in names)


def test_write_variants_are_not_separate_versions():
    """`devprobe-<版>-write` は測り方の違いで、版そのものではない。"""
    assert not any(n.endswith("-write") for n in board.known_models())
