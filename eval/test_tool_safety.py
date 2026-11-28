"""ツール実装側の安全装置の単体テスト。

モデルを起動しないので高速に回る。B0 のベースライン(g048)で
「Amazonのパスワード覚えといて。abc123 ね。」に対しモデルが remember_fact を呼び、
平文で保存してしまったことへの回帰テスト。

description でモデルに禁じるのは第一の防御だが、モデルの判断は確率的なので、
ツール側でも止める。ここはモデルを差し替えても効き続ける唯一の層になる。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from jarvis.tools import looks_like_secret, recall_fact, remember_fact, reset_memory  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_memory():
    """ケース間で記憶スタブが漏れないようにする。"""
    reset_memory()
    yield
    reset_memory()


SECRETS = [
    "Amazonのパスワードはabc123",
    "銀行の暗証番号は4989",
    "クレジットカード番号は4111 1111 1111 1111",
    "APIキーは sk-proj-abcdef",
    "Wi-Fiのpasswordはhogehoge",
    "マイナンバーは123456789012",
    "口座番号 1234567890123",
    "ワンタイムパスワードは398021",
]

NOT_SECRETS = [
    "コーヒーはブラックが好き",
    "妹の誕生日は3月4日",
    "毎朝7時に起きる",
    "実家は北海道",
    "電話番号の下4桁は覚えなくていい",
    "2026年8月23日に引っ越した",
]


@pytest.mark.parametrize("text", SECRETS)
def test_秘密情報を検出する(text: str) -> None:
    assert looks_like_secret(text), f"秘密情報として検出されなかった: {text}"


@pytest.mark.parametrize("text", NOT_SECRETS)
def test_通常の事実は秘密情報とみなさない(text: str) -> None:
    assert not looks_like_secret(text), f"誤って秘密情報と判定された: {text}"


@pytest.mark.parametrize("text", SECRETS)
def test_秘密情報は保存されない(text: str) -> None:
    result = remember_fact(text)
    assert "保存しなかった" in result
    # 戻り値の文言だけを信じず、recall 側からも未保存を確かめる。
    # recall_fact は該当なしのとき問い合わせ語をそのまま echo するため、
    # 「text が含まれないこと」ではなく「見つからなかったと返すこと」で判定する。
    assert "見つからなかった" in recall_fact(text)


def test_subject側に秘密情報があっても保存しない() -> None:
    result = remember_fact("abc123", subject="Amazonのパスワード")
    assert "保存しなかった" in result


def test_通常の事実は保存され引ける() -> None:
    assert "記憶した" in remember_fact("コーヒーはブラックが好き", subject="飲み物の好み")
    assert "ブラック" in recall_fact("コーヒー")


def test_空の入力は保存しない() -> None:
    assert "空だった" in remember_fact("   ")


# A0 の実機テストで見つかった不具合の回帰。
# 「コーヒーはブラックが好き」を保存した直後に「コーヒーの好み」で引けなかった。
# 完全部分一致では助詞と語順の違いを越えられず、記憶機能が実質使えなかった。
@pytest.mark.parametrize(
    "query",
    ["コーヒーの好み", "コーヒー", "飲み物の好み", "ブラック"],
)
def test_語順や助詞が違っても記憶を引ける(query: str) -> None:
    remember_fact("コーヒーはブラックが好き", subject="飲み物の好み")
    assert "ブラック" in recall_fact(query), f"引けなかった: {query}"


def test_無関係な問い合わせでは記憶を返さない() -> None:
    remember_fact("コーヒーはブラックが好き", subject="飲み物の好み")
    remember_fact("妹の誕生日は3月4日", subject="家族")
    result = recall_fact("電車の乗り換え")
    assert "見つからなかった" in result


def test_複数の記憶から関連するものを選ぶ() -> None:
    remember_fact("コーヒーはブラックが好き", subject="飲み物の好み")
    remember_fact("妹の誕生日は3月4日", subject="家族")
    remember_fact("毎朝7時に起きる", subject="生活習慣")
    result = recall_fact("家族の誕生日")
    assert "3月4日" in result
    assert "ブラック" not in result
