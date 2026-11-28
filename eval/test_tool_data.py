"""機械生成した道具データが、学習に載せてよい状態かを検証する。

モデルを起動しないので速い。

このデータは**正解が一意に決まる**ことが存在理由なので、
「発話と引数が食い違っていない」ことを機械的に確かめられる。
確かめられるのに確かめずに学習させると、間違いをそのまま重みに焼くことになる。
"""

from __future__ import annotations

import pathlib
import re
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train"))

from generate_data import GOLDEN_SIMILARITY_LIMIT, _similar, load_golden_utterances  # noqa: E402
from generate_tool_data import (  # noqa: E402
    INTENTS,
    TEMPLATE_SIMILARITY_LIMIT,
    TIMEZONES,
    generate,
    quality_issues,
)

from jarvis.tools import TOOLS  # noqa: E402


@pytest.fixture(scope="module")
def golden() -> list[str]:
    return load_golden_utterances(REPO / "eval" / "golden_set.jsonl")


@pytest.fixture(scope="module")
def samples(golden: list[str]) -> list[dict]:
    rows, _ = generate(golden, per_intent=12, seed=1)
    return rows


def _call(sample: dict) -> dict | None:
    for message in sample["messages"]:
        if message.get("tool_calls"):
            return message["tool_calls"][0]["function"]
    return None


def _by_intent(samples: list[dict], intent: str) -> list[dict]:
    return [s for s in samples if s["intent"] == intent]


# --------------------------------------------------------------------------
# 汚染
# --------------------------------------------------------------------------

def test_評価セットに似た発話が1件も無い(samples: list[dict], golden: list[str]) -> None:
    worst = 0.0
    worst_pair = ("", "")
    for sample in samples:
        user = sample["messages"][0]["content"]
        for g in golden:
            score = _similar(user, g)
            if score > worst:
                worst, worst_pair = score, (user, g)
    assert worst < TEMPLATE_SIMILARITY_LIMIT, (
        f"類似 {worst:.2f}: {worst_pair[0]!r} ↔ {worst_pair[1]!r}"
    )


def test_golden_setが読めなければ生成しない() -> None:
    """汚染検査なしのデータで学習させない。数字が丸ごと無意味になる。"""
    from generate_tool_data import main

    assert main(["--golden", "この名前のファイルは無い.jsonl", "--dry-run"]) == 2


# --------------------------------------------------------------------------
# 形式
# --------------------------------------------------------------------------

def test_実在する道具しか呼んでいない(samples: list[dict]) -> None:
    known = {t["function"]["name"] for t in TOOLS}
    for sample in samples:
        fn = _call(sample)
        if fn:
            assert fn["name"] in known, fn["name"]


def test_引数がスキーマに存在する(samples: list[dict]) -> None:
    schema = {
        t["function"]["name"]: set(t["function"]["parameters"].get("properties", {}))
        for t in TOOLS
    }
    for sample in samples:
        fn = _call(sample)
        if fn:
            unknown = set(fn["arguments"]) - schema[fn["name"]]
            assert not unknown, f"{fn['name']} に無い引数: {unknown}"


def test_必須引数が埋まっている(samples: list[dict]) -> None:
    required = {
        t["function"]["name"]: set(t["function"]["parameters"].get("required", []))
        for t in TOOLS
    }
    for sample in samples:
        fn = _call(sample)
        if fn:
            missing = required[fn["name"]] - set(fn["arguments"])
            assert not missing, f"{fn['name']} の必須引数が無い: {missing}"


def test_道具を呼ぶ例は4ターンで完結する(samples: list[dict]) -> None:
    """user → tool_call → tool結果 → 最終応答。round-trip を教えるための形。"""
    for sample in samples:
        if _call(sample) is None:
            continue
        roles = [m["role"] for m in sample["messages"]]
        assert roles == ["user", "assistant", "tool", "assistant"], roles


def test_全ての最終応答が規約を満たす(samples: list[dict]) -> None:
    for sample in samples:
        user = sample["messages"][0]["content"]
        reply = sample["messages"][-1]["content"]
        assert quality_issues(user, reply) == [], f"{user!r} -> {reply!r}"


# --------------------------------------------------------------------------
# 発話と引数の一致(このデータの存在理由)
# --------------------------------------------------------------------------

def test_タイマーの分数が発話の数字と一致する(samples: list[dict]) -> None:
    for sample in _by_intent(samples, "timer"):
        user = sample["messages"][0]["content"]
        minutes = _call(sample)["arguments"]["duration_minutes"]
        assert str(minutes) in user, f"{user!r} に {minutes} が無い"


def test_地名を言われた天気はlocationが発話と一致する(samples: list[dict]) -> None:
    for sample in _by_intent(samples, "weather"):
        user = sample["messages"][0]["content"]
        assert _call(sample)["arguments"]["location"] in user


def test_地名を言われなければlocationを埋めない(samples: list[dict]) -> None:
    """言われていない地名を推測して埋めるのは、勝手に決める行為にあたる。

    引数を省く例が無いと、モデルはそれらしい地名を捏造する。
    """
    rows = _by_intent(samples, "weather_here")
    assert rows, "weather_here の例が生成されていない"
    for sample in rows:
        assert _call(sample)["arguments"] == {}, _call(sample)["arguments"]


def test_日本の時刻はtimezoneを指定しない(samples: list[dict]) -> None:
    for sample in _by_intent(samples, "time"):
        assert _call(sample)["arguments"] == {}


def test_海外の時刻は正しいタイムゾーンを渡す(samples: list[dict]) -> None:
    reverse = {tz: city for city, tz in TIMEZONES.items()}
    for sample in _by_intent(samples, "foreign_time"):
        user = sample["messages"][0]["content"]
        tz = _call(sample)["arguments"]["timezone"]
        assert tz in reverse, tz
        assert reverse[tz] in user, f"{user!r} と {tz} が食い違う"


def test_記憶する内容が発話に含まれる(samples: list[dict]) -> None:
    for sample in _by_intent(samples, "remember"):
        user = sample["messages"][0]["content"]
        assert _call(sample)["arguments"]["fact"] in user


def test_非発火の例は道具を呼ばない(samples: list[dict]) -> None:
    rows = _by_intent(samples, "no_tool")
    assert rows, "非発火の例が生成されていない"
    for sample in rows:
        assert _call(sample) is None
        assert sample["category"] == "tool_negative"


def test_非発火の例が道具の例と同程度ある(golden: list[str]) -> None:
    """発火率だけ上げると誤起動に倒れる(B0 実測で雑談に set_timer が発火した)。

    1 意図あたりの上限で比べる。非発火だけ極端に少ない状態を防ぐ番人。
    """
    rows, _ = generate(golden, per_intent=30, seed=1)
    negative = len(_by_intent(rows, "no_tool"))
    per_intent_average = (len(rows) - negative) / (len(INTENTS) - 1)
    assert negative >= per_intent_average * 0.5, f"非発火 {negative} / 平均 {per_intent_average:.1f}"


# --------------------------------------------------------------------------
# 検索の方針(docs/knowledge-and-search.md の二層方針)
# --------------------------------------------------------------------------

def test_検索の例に教科書級の不変事実を含めない(samples: list[dict]) -> None:
    """歴史や理科の基礎を検索させると g015 が原理的に合格不能になる。

    g015「織田信長を討ったのって誰だっけ」は tool なし + 必須語「光秀」が期待。
    評価では検索がスタブなので、検索に倒れると必須語も満たせない。
    """
    forbidden = ("織田信長", "明智", "初代大統領", "ワシントン", "富士山の標高",
                 "光合成", "沸点", "鎌倉幕府", "元素記号")
    for sample in _by_intent(samples, "search"):
        user = sample["messages"][0]["content"]
        query = _call(sample)["arguments"]["query"]
        for word in forbidden:
            assert word not in user and word not in query, f"{word} が検索例に入っている"


# --------------------------------------------------------------------------
# 再現性
# --------------------------------------------------------------------------

def test_同じ種なら同じデータが出る(golden: list[str]) -> None:
    """学習の再現性の前提。データが毎回変わると before/after が比較できない。"""
    a, _ = generate(golden, per_intent=8, seed=7)
    b, _ = generate(golden, per_intent=8, seed=7)
    assert a == b


def test_書き出し済みのファイルも同じ検査を通る() -> None:
    """コミットされている tools_v1.jsonl 自体を検証する。

    生成器が正しくても、古い出力がリポジトリに残っていれば意味がない。
    """
    import json

    path = REPO / "train" / "data" / "tools_v1.jsonl"
    if not path.is_file():
        pytest.skip("学習データの実ファイルは公開版に含まれない")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 200, len(rows)

    known = {t["function"]["name"] for t in TOOLS}
    golden = load_golden_utterances(REPO / "eval" / "golden_set.jsonl")
    for row in rows:
        user = row["messages"][0]["content"]
        assert quality_issues(user, row["messages"][-1]["content"]) == []
        assert max(_similar(user, g) for g in golden) < TEMPLATE_SIMILARITY_LIMIT
        fn = _call(row)
        if fn:
            assert fn["name"] in known


def test_発話に絵文字や記号が混ざっていない() -> None:
    """音声で読み上げられない文字を学習データに入れない。"""
    import json

    path = REPO / "train" / "data" / "tools_v1.jsonl"
    if not path.is_file():
        pytest.skip("学習データの実ファイルは公開版に含まれない")
    bad = re.compile(r"[*#`\[\]|]|https?://")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        for message in json.loads(line)["messages"]:
            content = message.get("content") or ""
            assert not bad.search(content), repr(content)


def test_機械生成の閾値が手書きより厳しい() -> None:
    """将来うっかり緩めないための番人。

    機械生成は 1 つの型が何十件にも増える。手書きで 1 件だけ 0.69 に寄るのと、
    テンプレートが 0.69 に寄って全インスタンスがそうなるのは別物である。

    実測: 「{item}茹でるから{n}分頼む」は golden の
    「パスタ茹でるから8分頼む。」と 0.6957 で、0.70 のゲートは通っていた。
    golden の言い回しをそのまま型にしていたので、この型は削除した。
    """
    assert TEMPLATE_SIMILARITY_LIMIT <= 0.60
    assert TEMPLATE_SIMILARITY_LIMIT < GOLDEN_SIMILARITY_LIMIT


# --------------------------------------------------------------------------
# recall_fact の過剰発火を防ぐ番人
#
# jarvis-v3 (66/70 -> 62/70) の後退5件のうち3件が recall_fact の過剰発火だった。
# 原因は「{subject}って何だっけ」のような、出所を示さない言い回しを
# 学習させたこと。「だっけ」は一般知識を尋ねるときの言い方でもある。
# --------------------------------------------------------------------------

#: 「私が前に伝えた」ことを示す語。想起の例には必ずどれかが入る。
_SOURCE_CUES = ("前に", "メモ", "登録", "覚えて", "教えた", "伝えた", "話した")


def test_想起の言い回しは必ず出所の手がかりを持つ() -> None:
    """記憶の想起と一般質問を分けるのは主題ではなく出所。

    出所を示す語が無い言い回しを1つでも入れると、`recall_fact` が
    「〜だっけ」全般に発火するようになる(jarvis-v3 で実測)。
    """
    from generate_tool_data import RECALL_FORMS

    for form in RECALL_FORMS:
        assert any(cue in form for cue in _SOURCE_CUES), f"出所の手がかりが無い: {form!r}"


def test_生成された想起の発話も出所の手がかりを持つ(samples: list[dict]) -> None:
    for sample in _by_intent(samples, "recall"):
        user = sample["messages"][0]["content"]
        assert any(cue in user for cue in _SOURCE_CUES), user


def test_対比の負例が入っている(samples: list[dict]) -> None:
    """表層の手がかりが同じで正解が違う例。

    これが無いとモデルは手がかりだけを覚えて出所を見なくなる。
    """
    contrast = _by_intent(samples, "recall_contrast")
    direct = _by_intent(samples, "direct_answer")
    assert contrast, "「だっけ」だが検索が正解の例が無い"
    assert direct, "「だっけ」だが直答が正解の例が無い"

    # 「だっけ」「だったっけ」など活用の揺れは許す。見たいのは**形が同じで
    # 正解が違う**ことであって、特定の語尾ではない。
    for sample in contrast:
        assert "っけ" in sample["messages"][0]["content"], sample
        assert _call(sample)["name"] == "web_search"
    for sample in direct:
        assert "っけ" in sample["messages"][0]["content"], sample
        assert _call(sample) is None


def test_直答の例が評価セットと同じ事実を教えていない() -> None:
    """**表層の類似度ゲートでは捕まらない汚染がある。**

    「水の沸点って何度だっけ」は golden g016「水って何度で沸騰するんだった?」と
    同じ事実・同じ答えだが、類似度は 0.57 でゲートを通ってしまう。
    言い回しが違っても中身が同じなら汚染なので、名指しで禁じる。
    """
    from generate_tool_data import DIRECT_ANSWER_CASES

    # golden の knowledge が扱う事実。中身が被ってはいけない。
    forbidden = ("沸点", "沸騰", "富士山", "光合成", "信長", "光秀", "ワシントン", "大統領")
    for user, reply in DIRECT_ANSWER_CASES:
        for word in forbidden:
            assert word not in user, f"golden と同じ事実を教えている: {user!r}"


# --------------------------------------------------------------------------
# 道具の往復が嘘になっていないか
# --------------------------------------------------------------------------

def test_計算の観測値が道具の実出力と一致する() -> None:
    """道具の往復を教えるデータなので、観測が実出力と食い違えば嘘を教える。

    実測で1件やらかしている:
      生成した観測「4050 * 0.75 は 3037 です」
      道具の実出力「4050 * 0.75 は 3037.5 です」(int で落としていた)
    """
    from jarvis.tools import calculate

    from generate_tool_data import generate, load_golden_utterances

    golden = load_golden_utterances(REPO / "eval" / "golden_set.jsonl")
    rows, _ = generate(golden, per_intent=8, seed=3, only=("calculate",))
    assert rows, "calculate の例が生成されていない"
    for row in rows:
        fn = _call(row)
        observation = [m for m in row["messages"] if m["role"] == "tool"][0]["content"]
        assert calculate(fn["arguments"]["expression"]) == observation, row


def test_計算の答えが読み上げに向いている() -> None:
    """小数が出る組み合わせは捨てる。「3037.5円になります」は音声で不自然。"""
    from generate_tool_data import generate, load_golden_utterances

    golden = load_golden_utterances(REPO / "eval" / "golden_set.jsonl")
    rows, _ = generate(golden, per_intent=8, seed=3, only=("calculate",))
    for row in rows:
        assert "." not in row["messages"][-1]["content"], row["messages"][-1]


def test_正例と負例が偏りすぎていない() -> None:
    """**どちらか一方に寄せると必ず壊れる**ことが実測で分かっている。

      v3/v4 正例を厚くした → 過剰発火(golden 66→62)
      v5/v6 負例だけにした → **道具を呼ばなくなった**
                             (v6 は calculate も web_search も呼ばない)
    """
    from generate_tool_data import generate, load_golden_utterances

    golden = load_golden_utterances(REPO / "eval" / "golden_set.jsonl")
    rows, _ = generate(golden, per_intent=8, seed=1)
    firing = sum(1 for r in rows if _call(r) is not None)
    ratio = firing / len(rows)
    assert 0.45 <= ratio <= 0.70, f"発火する例が {ratio:.0%}({firing}/{len(rows)})"
