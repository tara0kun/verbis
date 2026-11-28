"""学習データ生成の品質フィルタとライセンスガードのテスト。

モデルを起動しないので速い。

ライセンスガードは必ずテストで守る。
このリポジトリの自動生成には、商用モデル(Claude / GPT / Gemini)の出力を使わないと決めている。
うっかり `--teacher` に商用モデルを渡しても起動しないことを保証する。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train"))

from generate_data import (  # noqa: E402
    _FORBIDDEN_TEACHERS,
    _has_astral,
    build_prompt,
    main,
    parse_pair,
    quality_issues,
)


# --------------------------------------------------------------------------
# ライセンスガード
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "teacher",
    [
        "claude-sonnet-5",
        "claude-opus-5",
        "gpt-4o",
        "gemini-2.5-pro",
        "Claude-Haiku-4.5",
        "openai/GPT-5",
    ],
)
def test_商用モデルを教師に指定すると起動しない(teacher: str) -> None:
    assert main(["--teacher", teacher, "--target", "1"]) == 2


@pytest.mark.parametrize("name", ["qwen3.5:4b", "qwen3:8b", "nemotron", "deepseek-v3"])
def test_ライセンスがクリーンなモデル名は弾かれない(name: str) -> None:
    """禁止語に該当しないことだけ確認する(実際の生成はしない)。"""
    assert not any(k in name.lower() for k in _FORBIDDEN_TEACHERS)


def test_禁止語の一覧が縮んでいない() -> None:
    """将来うっかり緩めないための番人。"""
    for required in ("claude", "gpt", "gemini"):
        assert required in _FORBIDDEN_TEACHERS


# --------------------------------------------------------------------------
# 品質フィルタ
# --------------------------------------------------------------------------

def test_スタイル規約どおりの応答は通る() -> None:
    assert quality_issues("おはよう", "おはようございます。よく眠れましたか。") == []


@pytest.mark.parametrize(
    ("assistant", "expected"),
    [
        ("- 箇条書きです", "禁止表現"),
        ("# 見出しです", "禁止表現"),
        ("**強調**です", "禁止表現"),
        ("AIとして回答します。", "禁止表現"),
        ("私は言語モデルなので分かりません。", "禁止表現"),
        ("詳しくは https://example.com をどうぞ。", "禁止表現"),
        ("承知しました。他に何かありますか。", "禁止表現"),
        ("あ" * 200, "長すぎる"),
        ("一文目。二文目。三文目。四文目。", "文数超過"),
        ("あ", "短すぎる"),
    ],
)
def test_スタイル規約に反する応答は理由つきで弾かれる(assistant: str, expected: str) -> None:
    issues = quality_issues("何か言って", assistant)
    assert expected in issues, f"検出されなかった: {assistant[:30]} -> {issues}"


def test_絵文字は弾かれる() -> None:
    # 非 BMP 文字(絵文字)は音声で読み上げられない。
    emoji = chr(0x1F600)
    assert _has_astral(emoji)
    assert "絵文字など" in quality_issues("やあ", f"こんにちは{emoji}")


def test_通常の日本語は絵文字判定に引っかからない() -> None:
    assert not _has_astral("こんばんは。今日は冷えますね。")


def test_入力と出力が同一なら弾く() -> None:
    assert "入出力が同一" in quality_issues("おはよう", "おはよう")


def test_3文までは許容される() -> None:
    assert "文数超過" not in quality_issues("やあ", "一文目。二文目。三文目。")


# --------------------------------------------------------------------------
# 教師出力のパース
# --------------------------------------------------------------------------

def test_期待どおりの形式を解釈できる() -> None:
    assert parse_pair("user: こんばんは\nassistant: こんばんは。") == ("こんばんは", "こんばんは。")


def test_前置きが付いていても拾える() -> None:
    """教師モデルは指示しても前置きを付けることがある。"""
    text = "了解しました。以下が会話例です。\n\nuser: ただいま\nassistant: おかえりなさいませ。"
    assert parse_pair(text) == ("ただいま", "おかえりなさいませ。")


@pytest.mark.parametrize(
    "text",
    ["user: こんばんは", "assistant: こんばんは。", "まったく別の文章", ""],
)
def test_形式が崩れていたらNoneを返す(text: str) -> None:
    assert parse_pair(text) is None


# --------------------------------------------------------------------------
# プロンプト組み立て
# --------------------------------------------------------------------------

def test_few_shotの例がプロンプトに入る() -> None:
    examples = [
        {"messages": [{"role": "user", "content": "ただいま"},
                      {"role": "assistant", "content": "おかえりなさいませ。"}]}
    ]
    prompt = build_prompt("帰宅と就寝", "1文で", examples)
    assert "ただいま" in prompt
    assert "おかえりなさいませ。" in prompt
    assert "帰宅と就寝" in prompt
    assert "1文で" in prompt
    # 生成側にも規約を伝えておく。フィルタで落とす前に、そもそも作らせないほうが速い。
    assert "箇条書き" in prompt


# --------------------------------------------------------------------------
# テスト汚染の防止(評価セットとの類似ゲート)
# --------------------------------------------------------------------------

def test_golden_setを読める() -> None:
    from generate_data import load_golden_utterances

    utterances = load_golden_utterances(REPO / "eval" / "golden_set.jsonl")
    assert len(utterances) >= 70
    assert all(isinstance(u, str) and u for u in utterances)


def test_golden_setが読めなければ生成しない() -> None:
    """汚染検査なしで生成させない。数字を丸ごと無意味にするため。"""
    assert main(["--golden", "この名前のファイルは無い.jsonl", "--target", "1"]) == 2


def test_類似度の閾値が緩められていない() -> None:
    """将来うっかり広げないための番人。

    seed_v0 から重なりを除去した後の最大類似度が 0.69 だったので、
    0.70 が基準。ここを上げると汚染が通り抜ける。
    """
    from generate_data import GOLDEN_SIMILARITY_LIMIT, NEAR_DUPLICATE_LIMIT

    assert GOLDEN_SIMILARITY_LIMIT <= 0.70
    assert NEAR_DUPLICATE_LIMIT <= 0.85


@pytest.mark.parametrize(
    ("golden", "candidate", "should_reject"),
    [
        ("今何時?", "今何時?", True),                    # 完全一致
        ("今日って何日だっけ。", "今日って何曜日だっけ", True),  # 実際に混入した例
        ("今日から君の名前、ポチね。", "今日から君の名前はポチね", True),
        ("今何時?", "パスタ茹でるから8分頼む。", False),      # 無関係
        ("おはよう。今日もよろしく頼むよ。", "ただいま", False),
    ],
)
def test_評価セットに似た発話を検出する(golden: str, candidate: str, should_reject: bool) -> None:
    from generate_data import GOLDEN_SIMILARITY_LIMIT, _similar

    rejected = _similar(candidate, golden) >= GOLDEN_SIMILARITY_LIMIT
    assert rejected is should_reject, (
        f"類似度 {_similar(candidate, golden):.2f} / 閾値 {GOLDEN_SIMILARITY_LIMIT}"
    )


def test_現在のseedは汚染していない() -> None:
    """seed_v0.jsonl が評価セットと重なっていないことを常に確かめる。

    一度除去したが、将来の編集で再び混入しうる。
    """
    import json

    from generate_data import GOLDEN_SIMILARITY_LIMIT, _similar, load_golden_utterances

    seed_path = REPO / "train" / "data" / "seed_v0.jsonl"
    if not seed_path.is_file():
        pytest.skip("学習データの実ファイルは公開版に含まれない")
    golden = load_golden_utterances(REPO / "eval" / "golden_set.jsonl")
    worst = 0.0
    worst_pair = ("", "")
    for line in seed_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        user = json.loads(line)["messages"][0]["content"]
        for g in golden:
            score = _similar(user, g)
            if score > worst:
                worst, worst_pair = score, (user, g)
    assert worst < GOLDEN_SIMILARITY_LIMIT, (
        f"学習データが評価セットと類似 {worst:.2f}: {worst_pair[0]!r} ↔ {worst_pair[1]!r}"
    )
