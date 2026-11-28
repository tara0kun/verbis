"""声で「いまのは失敗だ」と印をつける経路の回帰テスト。

なぜ要るか
----------
**`--wake`(ハンズフリー)ではスラッシュコマンドに到達できなかった。**
`jarvis/cli.py` の分岐が `_wake_once()` -> `run_turn()` -> `continue` で閉じており、
`wakeword.wait_for_wake` は無限マイクループなので **stdin を読む瞬間が無い**。

そのため `/bad` が原理的に打てなかった。`jarvis/journal.py` は `explicit` を
「**いちばん確実な信号**」と位置づけ、README は「次の学習データはここに溜まる
実物から出る」と書いているのに、**その信号が既定の入口では発生し得なかった**
(2026-09-05 に発覚)。しかも `jarvis/start.py` は既定が `--wake` で、
対話に入る直前に「`/bad 理由` と打つこと」と表示していた。

固定するのは 2 つ。

1. **誤爆しないこと。** 誤爆すると正常な往復が失敗として記録され、
   `explicit` が「いちばん確実」でなくなる。**信号の価値そのものが壊れる。**
   拾い漏らしはテキストモードの `/bad` で足せるが、誤爆は後から取り消せない。
2. **記録が実際に付くこと。** 判定だけ通って `journal` に届かないと、
   利用者は印をつけたつもりで何も残らない。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from jarvis import cli, journal  # noqa: E402

#: 印をつけたい言い方。STT の揺れ(句読点・「いま」表記)を含む。
MARKS = [
    "今のだめ", "いまのだめ", "今のはだめ", "いまのはだめ。",
    "今の違う", "今のは違う", "いまのは、違う",
    "今のなし", "今のはなし", "今の失敗", "いまの失敗",
    "今のはだめだった",
]

#: **絶対に拾ってはいけない言い方。** どれも普通の発話。
NOT_MARKS = [
    "今日はだめだったよ",      # 「だめ」を含むが直前を指していない
    "それは違うと思う",        # 「違う」を含むが意見
    "今の時間は?",            # 「今の」を含むが質問
    "今の天気は?",
    "今のニュース教えて",
    "今のところ大丈夫",
    "今日のご飯なし",
    "だめ", "違う", "なしで",  # 単語だけ。相槌と区別できない
    "今何時?",
]


@pytest.mark.parametrize("text", MARKS)
def test_失敗の申告として拾う(text: str) -> None:
    assert cli._is_voice_bad(text), f"拾えていない: {text}"


@pytest.mark.parametrize("text", NOT_MARKS)
def test_普通の発話を誤って拾わない(text: str) -> None:
    """**誤爆は後から取り消せない。** 拾い漏らしより厳しく見る。"""
    assert not cli._is_voice_bad(text), f"誤爆した: {text}"


def test_声で印をつけると_journal_に_explicit_で残る(tmp_path) -> None:
    """判定だけ通って記録に届かない、を防ぐ。"""
    journal.set_path(tmp_path / "journal.jsonl")
    try:
        journal.record("パスタ茹でるから8分測って", "承知しました。")
        cli._mark_bad_by_voice("今のはだめ", voice=False, speaker=0)
        turns = journal.load()
        assert turns[-1].failed is True
        assert turns[-1].reason == "explicit"
        assert turns[-1].note == "今のはだめ"
    finally:
        journal.set_path(None)


def test_記録が無くても落ちない(tmp_path) -> None:
    """起動直後に言われても例外にしない。"""
    journal.set_path(tmp_path / "empty.jsonl")
    try:
        cli._mark_bad_by_voice("今のはだめ", voice=False, speaker=0)
    finally:
        journal.set_path(None)
