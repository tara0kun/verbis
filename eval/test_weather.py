"""天気の取得と、失敗経路のテスト。

ネットワークには出ない。出ると日によって結果が変わり、テストが決定的でなくなる。
実 API の疎通は `python -m jarvis.weather` 相当の手動確認で行い、
ここでは**分岐と文言**だけを固定する。

守りたいのは 2 つ。

1. **評価の決定性。** 既定では実 API に出ない。出ると学習前後の比較が壊れる
2. **嘘をつかないこと。** 取れなかったときに推測で答えさせない。
   検索で一度これをやらかしている(`docs/knowledge-and-search.md`)
"""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import tools, weather  # noqa: E402


@pytest.fixture(autouse=True)
def _offline() -> None:
    weather.set_live(False)
    weather.clear_cache()
    yield
    weather.set_live(False)
    weather.clear_cache()


# --------------------------------------------------------------------------
# 評価の決定性
# --------------------------------------------------------------------------

def test_既定では実APIに出ない() -> None:
    """出ると日によって結果が変わり、学習前後の比較が成立しなくなる。"""
    assert weather.is_live() is False


def test_擬似データは決め打ちで返る() -> None:
    first = tools.get_weather("札幌")
    second = tools.get_weather("札幌")
    assert first == second
    assert "札幌" in first


def test_評価ハーネスが実APIを有効にしていない() -> None:
    for name in ("eval/harness.py", "eval/probe.py"):
        source = (REPO / name).read_text(encoding="utf-8")
        assert "weather.set_live(True)" not in source, name


# --------------------------------------------------------------------------
# 地名の解決
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("place", "expected"),
    [("東京", (35.69, 139.69)), ("札幌", (43.06, 141.35)), ("那覇", (26.21, 127.68))],
)
def test_座標表から引ける(place: str, expected: tuple[float, float]) -> None:
    """Open-Meteo のジオコーディングは日本語表記で 0 件を返す(実測)。

    「Sapporo」なら引けるが「札幌」は引けない。索引がラテン文字しか
    持っていないため。日本語で話しかける前提なので表が要る。
    """
    assert weather._lookup(place) == expected


@pytest.mark.parametrize("place", ["東京都", "北九州市", "松本市", "軽井沢町"])
def test_行政区分を落として引ける(place: str) -> None:
    assert weather._lookup(place) is not None


def test_表に無い地名はNoneを返す() -> None:
    """呼び出し側がジオコーディングに回すための合図。"""
    assert weather._lookup("あばばばば") is None


def test_主要な都道府県庁所在地が揃っている() -> None:
    """1つ欠けると、その県の人が使えない。抜けを防ぐ番人。"""
    for city in ("仙台", "名古屋", "大阪", "広島", "福岡", "金沢", "高松", "熊本"):
        assert weather._lookup(city) is not None, city


# --------------------------------------------------------------------------
# 天気コードの変換
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("code", "expected"),
    [(0, "快晴"), (3, "曇り"), (61, "雨"), (75, "大雪"), (95, "雷雨")],
)
def test_WMOコードを日本語にする(code: int, expected: str) -> None:
    assert weather._sky(code) == expected


def test_表に無いコードは近いものに丸める() -> None:
    """知らないコードで「不明」と言うより「雨」と言うほうが役に立つ。"""
    assert weather._sky(62) in ("雨", "強い雨")
    assert weather._sky(74) in ("雪", "大雪")


def test_コードが壊れていても落ちない() -> None:
    assert weather._sky(None) == "不明"
    assert weather._sky("あ") == "不明"


# --------------------------------------------------------------------------
# 読み上げ文
# --------------------------------------------------------------------------

def test_降水確率が低いときは言わない() -> None:
    """0パーセントを毎回言うと、音声では情報より雑音になる。"""
    text = weather.describe(weather.Forecast("東京", "晴れ", 28, 19, 10, "today"))
    assert "降水確率" not in text
    assert "東京の今日は晴れ" in text and "28度" in text


def test_降水確率が高ければ言う() -> None:
    text = weather.describe(weather.Forecast("那覇", "雨", 30, 26, 90, "tomorrow"))
    assert "降水確率90パーセント" in text
    assert "明日" in text


# --------------------------------------------------------------------------
# 失敗経路。ここが本題。
# --------------------------------------------------------------------------

def test_取れなかったときは推測を明示的に禁じる() -> None:
    """検索で一度これをやらかしている。

    失敗時に「得られなかった」とだけ返したら、モデルはそれを
    「では自分の知識で答えよう」と解釈し、古い情報を自信満々に述べた。
    天気で同じことが起きると嘘の予報になる。
    """
    text = weather.unavailable("札幌", "today")
    assert "取得できなかった" in text
    assert "推測で天気を答えてはいけない" in text
    assert "正直に" in text


def test_取れなければ正直に言う(monkeypatch: pytest.MonkeyPatch) -> None:
    weather.set_live(True)
    monkeypatch.setattr(weather, "fetch", lambda place=None, when="today": None)
    result = tools.get_weather("札幌")
    assert "取得できなかった" in result
    assert "推測で天気を答えてはいけない" in result


def test_取れたら読み上げ文を返す(monkeypatch: pytest.MonkeyPatch) -> None:
    weather.set_live(True)
    monkeypatch.setattr(
        weather, "fetch",
        lambda place=None, when="today": weather.Forecast("札幌", "雪", 1, -4, 80, "today"),
    )
    assert tools.get_weather("札幌") == "札幌の今日は雪、最高1度、最低-4度、降水確率80パーセントです"


def test_扱えない期間は断る() -> None:
    assert "扱えない" in tools.get_weather("東京", "来週")


def test_通信が失敗しても例外を投げない(monkeypatch: pytest.MonkeyPatch) -> None:
    """天気が取れないことは会話として扱う。例外が出ると対話全体が落ちる。"""
    import httpx

    class Boom:
        def __init__(self, *a, **k): ...
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get(self, *a, **k): raise httpx.ConnectError("落ちている")

    monkeypatch.setattr(weather.httpx, "Client", Boom)
    assert weather.fetch("東京") is None
