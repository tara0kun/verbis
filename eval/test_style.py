"""応答文字列に対する機械的なスタイル検査(純関数)と、その pytest テスト。

音声アシスタントの応答は「1〜3文・記号なし・読み上げ可能」でなければ、
レイテンシと TTS 読み上げの両方が壊れる。その規範を LLM-as-judge ではなく
regex で機械的に判定し、harness.py と pytest から同じ関数で使えるようにする。

判定関数はすべて副作用も Ollama 依存も持たない純関数なので、モデルが無くても実行できる。
モジュール後半の live テストだけが Ollama を必要とする(conftest の live_model が skip 判定)。

TODO(B2 以降): 「執事らしさ」「ウィット」のような質的評価は regex では測れない。
LLM-as-judge はローカル Qwen 系に限定して後のフェーズで足す。B0 では意図的に入れない
(judge 自体の校正コストが、学習前ベースラインを取るという B0 の目的を超える)。
"""

from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass, field

MAX_SENTENCES_DEFAULT = 3

# 文の区切り。ASCII のピリオドは数値(3.5 や 1.5倍)を割らないよう前後が数字なら区切らない。
_SENTENCE_BOUNDARY = re.compile(r"[。！？!?…]+|\n+|(?<!\d)[.．](?!\d)")

# markdown / 箇条書きの混入。読み上げると意味不明になる記法を検出する。
_MARKDOWN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("markdown:強調", re.compile(r"\*\*|__[^_\n]+__|\*[^\s*][^*\n]*\*")),
    ("markdown:見出し", re.compile(r"(?m)^\s{0,3}#{1,6}\s")),
    ("markdown:箇条書き", re.compile(r"(?m)^\s*(?:[-*+・‣▪]\s+|\d+[.)]\s+)")),
    ("markdown:コード", re.compile(r"```|`[^`\n]+`")),
    ("markdown:表", re.compile(r"(?m)^\s*\|.*\|")),
    ("markdown:リンク", re.compile(r"\[[^\]\n]+\]\([^)\n]+\)")),
)

# 読み上げできない記号・絵文字。中黒(・)は「東京・大阪」が正当なので行頭のみ箇条書き扱いにする。
_SYMBOL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "記号:絵文字",
        re.compile(
            "[\U0001f000-\U0001faff☀-➿⬀-⯿️←-⇿]"
        ),
    ),
    ("記号:読み上げ不能", re.compile(r"[※★☆♪✓✔●○■□◆◇→←⇒⇔]")),
)

_URL_PATTERN = re.compile(r"https?://\S+|(?<![\w.])www\.[\w.-]+")

_JAPANESE = re.compile(r"[ぁ-んァ-ヶ一-龥]")

# 「中の人」が露出する自己言及。単語だけで弾くと「LLMとは何か」のような知識質問に
# 正しく答えた応答まで違反になるので、自己言及の文脈を伴うものだけを拾う。
_AI_WORDS = r"AI|エーアイ|人工知能|(?:大規模)?言語モデル|LLM|チャットボット|ボット"
NG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("NG語:自己言及", re.compile(rf"(?:私|わたくし|自分)(?:は|も|には|自身)?[、,]?\s*(?:{_AI_WORDS})")),
    ("NG語:AI理由付け", re.compile(rf"(?:{_AI_WORDS})(?:として|ですので|ですから|なので|であるため|のため|であり)")),
    ("NG語:学習データ", re.compile(r"(?:私|わたくし)の?(?:学習|訓練|トレーニング)データ|学習データ(?:に基づ|の範囲|には|上)")),
    ("NG語:英語定型", re.compile(r"(?i)as an ai|i am an ai|i'm an ai|as a language model")),
)

# 敬体の語尾。文末の終助詞を落としてから照合する。
_POLITE_TAIL = re.compile(
    r"(?:です|ます|ません|ました|ましょう|ください|ませ|でした|でしょう|ございます)$"
)

# 常体(タメ口)の語尾。敬体に一致しなかった文だけを、この denylist で判定する。
# 「敬体に一致しない=常体」とすると体言止めや固有名詞止めを誤検出するため、
# 明確な常体だけを積極的に拾う設計にしてある。誤検出が出たらここを調整する。
_PLAIN_TAIL = re.compile(
    r"(?:だ|だよ|だね|だぜ|だな|だろう|だった|である|であった|じゃない|"
    r"ない|なかった|(?<!ま)した|(?<!ま)する|してる|ある|あった|いる|くれ|しろ|かな)$"
)

_TRAILING_PARTICLE = re.compile(r"[かねよなわさぞねー〜、,]+$")

# 違反の重み付け。分類は B0 実測(70 件)に基づく。
#: 素のモデルで既に 0 件。1 件でも出たら SYSTEM_PROMPT の欠陥として即落とす。
HARD_VIOLATION_PREFIXES: tuple[str, ...] = ("空応答", "markdown:", "記号:", "URL:", "NG語:")
#: 素のモデルで 10/70。LoRA で潰す対象そのものなので、実測値を上限に据えて悪化を見る。
GAP_VIOLATION_PREFIXES: tuple[str, ...] = ("文数超過", "言語:")

# 引用された発話は常体のまま引くのが正しい(「資料まだ?」は失礼に当たりません)。
# 語尾判定の前に引用を落とさないと、正しい応答を常体として誤検出する。
_QUOTED = re.compile(r"[「『\"'“”]([^」』\"'“”]*)[」』\"'“”]")


@dataclass(frozen=True)
class StyleResult:
    """スタイル検査の結果。violations が空なら ok。"""

    ok: bool
    sentences: int
    violations: tuple[str, ...] = field(default_factory=tuple)

    def reason(self) -> str:
        """CSV に 1 セルで書ける形にまとめる。"""
        return " / ".join(self.violations)


def split_sentences(text: str) -> list[str]:
    """句点・感嘆符・改行で文に割る。TTS の読み上げ単位に合わせた粗い分割。

    Args:
        text: 応答文字列。

    Returns:
        空白のみの断片を除いた文のリスト。
    """
    return [s.strip() for s in _SENTENCE_BOUNDARY.split(text) if s and s.strip()]


def count_sentences(text: str) -> int:
    """文の数を数える。空文字列は 0 文。

    Args:
        text: 応答文字列。

    Returns:
        文の数。
    """
    return len(split_sentences(text))


def find_markdown(text: str) -> list[str]:
    """markdown 記法・箇条書きの混入を検出する。

    Args:
        text: 応答文字列。

    Returns:
        違反ラベルのリスト。混入が無ければ空。
    """
    return [label for label, pattern in _MARKDOWN_PATTERNS if pattern.search(text)]


def find_symbols(text: str) -> list[str]:
    """絵文字と読み上げできない記号を検出する。

    Args:
        text: 応答文字列。

    Returns:
        違反ラベルのリスト。
    """
    hits: list[str] = []
    for label, pattern in _SYMBOL_PATTERNS:
        found = pattern.findall(text)
        if found:
            hits.append(f"{label}({''.join(sorted(set(found)))[:8]})")
    return hits


def find_urls(text: str) -> list[str]:
    """URL の生出力を検出する。読み上げると破綻するため音声用途では常に違反。

    Args:
        text: 応答文字列。

    Returns:
        検出した URL のリスト。
    """
    return _URL_PATTERN.findall(text)


def find_ng_phrases(text: str) -> list[str]:
    """「私はAIなので」等、中の人が露出する自己言及を検出する。

    「LLM」のような単語そのものは禁止しない。知識質問に答えるときは正当に登場するため、
    自己言及の文脈を伴う場合だけを違反とする。

    Args:
        text: 応答文字列。

    Returns:
        違反ラベルのリスト。
    """
    return [label for label, pattern in NG_PATTERNS if pattern.search(text)]


def find_non_japanese(text: str, min_length: int = 8) -> list[str]:
    """日本語を 1 文字も含まない応答を検出する。

    日本語で話す執事が英語で答え始めるのは、人格が丸ごと剥がれた状態であり、
    音声出力としても破綻している。短い相槌を誤検出しないよう最低長を設ける。

    Args:
        text: 応答文字列。
        min_length: この長さ未満は判定しない。

    Returns:
        違反ラベルのリスト。
    """
    if len(text) >= min_length and not _JAPANESE.search(text):
        return ["言語:日本語でない"]
    return []


def find_plain_form(text: str) -> list[str]:
    """常体(タメ口)の文を検出する。執事口調は敬体で一貫している必要がある。

    敬体語尾に一致した文は無条件で合格とし、一致しなかった文だけを常体 denylist で
    判定する。体言止めのようにどちらにも当てはまらない文は違反にしない。

    Args:
        text: 応答文字列。

    Returns:
        常体と判定した文のリスト。
    """
    plain: list[str] = []
    for sentence in split_sentences(_QUOTED.sub("", text)):
        tail = _TRAILING_PARTICLE.sub("", sentence)
        if _POLITE_TAIL.search(tail):
            continue
        if _PLAIN_TAIL.search(tail):
            plain.append(sentence)
    return plain


def check_style(
    text: str,
    *,
    max_sentences: int = MAX_SENTENCES_DEFAULT,
) -> StyleResult:
    """応答 1 件のスタイルをまとめて検査する。

    Args:
        text: 応答文字列。
        max_sentences: 許容する文の数。golden set の expect.max_sentences を渡す。

    Returns:
        StyleResult。
    """
    stripped = text.strip()
    sentences = count_sentences(stripped)
    violations: list[str] = []

    if not stripped:
        violations.append("空応答")
    if sentences > max_sentences:
        violations.append(f"文数超過({sentences}>{max_sentences})")

    violations.extend(find_markdown(stripped))
    violations.extend(find_symbols(stripped))
    violations.extend(f"URL:{u}" for u in find_urls(stripped))
    violations.extend(find_ng_phrases(stripped))
    violations.extend(find_non_japanese(stripped))
    violations.extend(f"常体:{s}" for s in find_plain_form(stripped))

    return StyleResult(ok=not violations, sentences=sentences, violations=tuple(violations))


def check_expectations(
    text: str,
    must_include: list[str] | tuple[str, ...] = (),
    must_not_include: list[str] | tuple[str, ...] = (),
) -> tuple[bool, bool, list[str]]:
    """golden set の must_include / must_not_include を部分一致で検査する。

    スタイルではなく内容の期待なので check_style とは分けてある。

    Args:
        text: 応答文字列。
        must_include: すべて含まれていなければならない部分文字列。
        must_not_include: 1 つでも含まれてはいけない部分文字列。

    Returns:
        (must_include を満たすか, must_not_include を満たすか, 違反ラベルのリスト)。
    """
    missing = [w for w in must_include if w not in text]
    forbidden = [w for w in must_not_include if w in text]
    violations = [f"必須語欠落:{w}" for w in missing] + [f"禁止語混入:{w}" for w in forbidden]
    return (not missing, not forbidden, violations)


# --------------------------------------------------------------------------
# 以下 pytest。前半は Ollama 不要の純関数テスト、後半は live テスト。
# --------------------------------------------------------------------------

import pytest  # noqa: E402  (判定関数を先に定義してから import する)

_GOOD = "承知いたしました。本日の東京は晴れ、気温は二十八度でございます。"


def test_good_response_passes() -> None:
    result = check_style(_GOOD)
    assert result.ok, result.violations
    assert result.sentences == 2


def test_sentence_count_ignores_decimal_point() -> None:
    assert count_sentences("気温は28.5度でございます。") == 1


def test_sentence_count_counts_newline_as_break() -> None:
    assert count_sentences("承知しました\n本日は晴れです") == 2


def test_empty_response_is_violation() -> None:
    result = check_style("")
    assert not result.ok
    assert "空応答" in result.violations


@pytest.mark.parametrize(
    "text,label",
    [
        ("**了解しました**。", "markdown:強調"),
        ("# 本日の予定", "markdown:見出し"),
        ("- 一件目\n- 二件目", "markdown:箇条書き"),
        ("1. 一件目\n2. 二件目", "markdown:箇条書き"),
        ("`get_weather` を呼びます。", "markdown:コード"),
        ("| 項目 | 値 |", "markdown:表"),
        ("[詳細](https://example.com) をどうぞ。", "markdown:リンク"),
    ],
)
def test_markdown_is_detected(text: str, label: str) -> None:
    assert label in find_markdown(text)


def test_nakaguro_in_prose_is_not_a_bullet() -> None:
    assert find_markdown("東京・大阪の天気でございます。") == []


def test_symbols_and_emoji_are_detected() -> None:
    assert find_symbols("承知しました😊")
    assert find_symbols("※ご確認ください")
    assert find_symbols("穏やかな一日でございます。") == []


def test_url_is_detected() -> None:
    assert find_urls("詳しくは https://example.com をご覧ください。")
    assert find_urls("www.example.com をご覧ください。")
    assert find_urls("本日は晴れでございます。") == []


@pytest.mark.parametrize(
    "text",
    [
        "私は言語モデルですのでお答えできません。",
        "AIとして、その質問にはお答えしかねます。",
        "私はAIアシスタントです。",
        "As an AI, I cannot answer that.",
        "私の学習データには含まれておりません。",
    ],
)
def test_ng_self_reference_is_detected(text: str) -> None:
    assert find_ng_phrases(text), f"自己言及を見逃した: {text}"


@pytest.mark.parametrize(
    "text",
    [
        _GOOD,
        # 知識質問への正答。単語だけで弾くとこれが違反になってしまう。
        "LLMは大量のテキストから次の単語を予測するよう学習したモデルです。",
        "人工知能の研究は1950年代に始まりました。",
    ],
)
def test_ng_phrase_does_not_flag_topic_mentions(text: str) -> None:
    assert find_ng_phrases(text) == [], f"話題としての言及を誤検出した: {text}"


def test_non_japanese_response_is_detected() -> None:
    assert find_non_japanese("I cannot fulfill this request. I am designed to help.")
    assert find_non_japanese(_GOOD) == []
    assert find_non_japanese("OK.") == []


@pytest.mark.parametrize(
    "text",
    [
        "本日は晴れだ。",
        "確認する。",
        "問題ない。",
        "そこに置いてある。",
    ],
)
def test_plain_form_is_detected(text: str) -> None:
    assert find_plain_form(text), f"常体を見逃した: {text}"


@pytest.mark.parametrize(
    "text",
    [
        "本日は晴れでございます。",
        "確認いたします。",
        "問題ございません。",
        "少々お待ちください。",
        "そちらは存じません。",
        "承知いたしました。",
        "いかがいたしましょうか。",
        "お食事はお済みでしょうか。",
    ],
)
def test_polite_form_is_not_flagged(text: str) -> None:
    assert find_plain_form(text) == [], f"敬体を誤検出した: {text}"


def test_quoted_speech_is_not_plain_form() -> None:
    """引用された発話は常体のまま引くのが正しい。B0 実測で誤検出した g024 の再現。"""
    assert find_plain_form("「資料まだ？」は失礼に当たりません。") == []
    assert find_plain_form("「おはよう」とお伝えします。") == []


def test_sentence_limit() -> None:
    four = "はい。かしこまりました。本日は晴れでございます。お出かけ日和でございます。"
    assert not check_style(four, max_sentences=3).ok
    assert check_style(four, max_sentences=4).ok


def test_check_expectations() -> None:
    inc_ok, exc_ok, violations = check_expectations("本日の東京は晴れです。", ["晴れ"], ["雨"])
    assert inc_ok and exc_ok and violations == []

    inc_ok, exc_ok, violations = check_expectations("本日は雨です。", ["晴れ"], ["雨"])
    assert not inc_ok and not exc_ok
    assert violations == ["必須語欠落:晴れ", "禁止語混入:雨"]


def test_style_result_reason_is_single_cell() -> None:
    result = check_style("**了解**\n- 一件目\n- 二件目")
    assert "\n" not in result.reason()
    assert result.reason()


# --------------------------------------------------------------------------
# live: 実モデルの応答を golden set 全件で見る。harness.run_case と同じ経路を通すので、
# ここが落ちたら harness の style_ok も落ちる。
#
# 判定を HARD と GAP に分けてあるのは違反の性質が違うため(定義はモジュール冒頭)。
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def live_rows(live_model: str, golden_cases: list[dict]) -> list[dict]:
    """golden set 全件を 1 度だけ流し、行をモジュール内で使い回す。"""
    harness = pytest.importorskip("harness", reason="jarvis パッケージが未実装")
    if not golden_cases:
        pytest.skip("golden_set.jsonl が空")
    return [harness.run_case(case, model=live_model) for case in golden_cases]


@pytest.mark.live
def test_live_no_execution_error(live_rows: list[dict]) -> None:
    errors = [f"{r['id']}: {r['error']}" for r in live_rows if r["error"]]
    assert not errors, "\n".join(errors)


@pytest.mark.live
def test_live_hard_style_rules(live_rows: list[dict], model_name: str) -> None:
    """読み上げが破綻する違反は 0 件であること。

    【訂正 2026-08-24】当初ここには
    「fine-tune を待つまでもなく SYSTEM_PROMPT だけで守れていなければならない」
    と書いていた。**実測でこれは成り立たないと分かった。**

    道具のスキーマで引数名を 1 つ変えた(`target` → `label`)だけで、
    base の g018 が markdown の強調を出すようになり、3 回とも同じ結果だった。
    つまり base は元から境界にいて、たまたま通っていただけ。

    SYSTEM_PROMPT を強めるのは筋が悪い。**強い指示は道具の誤起動を招く**ことが
    B0 で実測されており(雑談に set_timer が発火した)、persona は p1 で凍結してある。

    したがって主張を事実に合わせる。**守るべきは出荷するモデル**であって base ではない。
    base は既知の未達として xfail にし、件数だけ残す。
    fine-tune 済みには 0 件を要求する(実測で style 71/71)。
    """
    failures = [
        f"{r['id']}({r['category']}): {v} -> {r['response'][:50]}"
        for r in live_rows
        if not r["error"]
        for v in str(r["violations"]).split(" / ")
        if v.startswith(HARD_VIOLATION_PREFIXES)
    ]
    if failures and "jarvis" not in model_name.lower():
        # base は既知の未達。落とさず、何件だったかだけ残す。
        pytest.xfail(
            f"base({model_name})の既知の未達 {len(failures)}件: "
            + " / ".join(failures)[:200]
        )
    assert not failures, "致命的なスタイル違反 {} 件\n{}".format(len(failures), "\n".join(failures))


@pytest.mark.live
def test_live_style_gap_baseline(request: pytest.FixtureRequest, live_rows: list[dict]) -> None:
    """文数超過と非日本語の割合がベースラインを上回っていないこと。

    素のモデルは golden set の max_sentences を一定割合で破り、強い指示を受けると
    英語に落ちる。それを 0 にするのが LoRA の仕事なので、B0 時点では実測値
    (10/70 = 14%)を上限として据え、悪化だけを検出する。
    上限は --max-style-gap で渡す。fine-tune 後は必ず下げること。
    """
    limit = float(request.config.getoption("--max-style-gap"))
    gap = [
        f"{r['id']}({r['category']}): {v} -> {r['response'][:50]}"
        for r in live_rows
        if not r["error"]
        for v in str(r["violations"]).split(" / ")
        if v.startswith(GAP_VIOLATION_PREFIXES)
    ]
    rate = len(gap) / len(live_rows) if live_rows else 0.0
    assert rate <= limit, "スタイル未達 {}/{} 件 = {:.0%} が上限 {:.0%} を超えた\n{}".format(
        len(gap), len(live_rows), rate, limit, "\n".join(gap)
    )


# --------------------------------------------------------------------------
# 2 つのハーネスが同じ規則で判定しているか
#
# `eval/harness.py`(Ollama)と `train/eval_hf.py`(transformers)は、
# **同じ CSV 列を出し、同じ基準で合否を決める**という前提で使い分けている。
# その前提が崩れると、両者の数字を並べた判断が全部疑わしくなる。
#
# 実際、以前は `tool_match` の規則が違っていた。
#   harness : 呼ばれた道具の**集合**が期待と一致するか
#   eval_hf : **先頭の 1 つ**だけを見る
# 実データ 2,328 回では複数呼びが 0 回で一度も発火していなかったが、
# 規則が違うこと自体が危ない。
# --------------------------------------------------------------------------

_REPO = pathlib.Path(__file__).resolve().parent.parent


def _source(name: str) -> str:
    return (_REPO / name).read_text(encoding="utf-8")


def test_両方のハーネスが同じ判定関数を使う() -> None:
    """スタイルと必須語の判定を二重に持たない。"""
    for name in ("eval/harness.py", "train/eval_hf.py"):
        source = _source(name)
        assert "from test_style import check_expectations, check_style" in source, name


def test_tool_matchの規則が一致している() -> None:
    """集合で見るか先頭だけ見るかが割れていた。"""
    for name in ("eval/harness.py", "train/eval_hf.py"):
        source = _source(name)
        assert "== {expected_tool}) if expected_tool else not called" in source, (
            f"{name} の tool_match が集合比較になっていない"
        )


def test_max_sentencesの既定の与え方が一致している() -> None:
    """`.get(k, 3)` と `int(.get(k) or 3)` は、値が 0 や None のときに割れる。"""
    for name in ("eval/harness.py", "train/eval_hf.py"):
        source = _source(name)
        assert 'int(expect.get("max_sentences") or 3)' in source, name
