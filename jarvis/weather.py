"""天気予報を実際に取りに行く。

なぜ Open-Meteo か
------------------
**API キーが要らない**から。個人の趣味プロジェクトで、鍵の管理と
無料枠の監視を増やしたくない。商用利用でなければ無償で使える。

    ジオコーディング https://geocoding-api.open-meteo.com/v1/search
    予報             https://api.open-meteo.com/v1/forecast

失敗経路を先に設計する
----------------------
`docs/knowledge-and-search.md` で学んだことをここでも守る。
**外部データ源は、成功経路より失敗経路を先に設計する。**
検索が空を返したとき、モデルは黙って自分の記憶から答えて古い情報を
自信満々に述べた。天気で同じことが起きると「明日は晴れです」と嘘をつく。

したがって取れなかったときは、**推測を明示的に禁じる文言**を返す。

評価の決定性
------------
実際に取りに行くと日によって結果が変わるので、`LIVE_WEATHER` は既定 False。
評価ハーネスは決め打ちの擬似データを使い、対話 CLI が起動時に有効化する。
`LIVE_SEARCH` と同じ仕組みで、理由も同じ。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Final

import httpx

__all__ = [
    "set_stub",
    "stub_allowed","Forecast", "describe", "fetch", "set_live", "is_live"]

_GEOCODE_URL: Final[str] = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL: Final[str] = "https://api.open-meteo.com/v1/forecast"

#: 通信の打ち切り。音声対話では黙っている時間が体感を殺すので短くする。
#: 検索で 4 秒にしたのと同じ理由(`docs/knowledge-and-search.md`)。
_TIMEOUT: Final[float] = 4.0

#: 結果を持っておく秒数。天気は分単位では変わらない。
#: 「東京の天気は」を続けて聞かれるのは普通にあるので、そこで待たせない。
_TTL: Final[float] = 900.0

#: 地名を言われなかったときの既定。
DEFAULT_LOCATION: Final[str] = "東京"

#: WMO の天気コード → 日本語。読み上げるので短い語にする。
#: 表に無いコードは「不明」ではなく最も近い語に丸める(下の _sky を参照)。
_WMO: Final[dict[int, str]] = {
    0: "快晴", 1: "晴れ", 2: "薄曇り", 3: "曇り",
    45: "霧", 48: "霧",
    51: "小雨", 53: "小雨", 55: "雨",
    56: "凍雨", 57: "凍雨",
    61: "雨", 63: "雨", 65: "強い雨",
    66: "凍雨", 67: "凍雨",
    71: "雪", 73: "雪", 75: "大雪", 77: "雪",
    80: "にわか雨", 81: "にわか雨", 82: "激しいにわか雨",
    85: "にわか雪", 86: "にわか雪",
    95: "雷雨", 96: "雷を伴う雨", 99: "激しい雷雨",
}

#: 日本語の地名 → (緯度, 経度)。**ジオコーディングを介さず直接引く。**
#:
#: 表を持つのは実測に基づく。Open-Meteo のジオコーディングは
#: ラテン文字の名前しか索引していないため、「札幌」では 0 件になる
#: (「Sapporo」なら引ける)。日本語で話しかける前提なので表が要る。
#:
#: ついでに HTTP の往復が 2 回から 1 回に減る。音声対話ではこれが体感に効く。
#: 表に無い地名はローマ字化できないので、ジオコーディングに投げて
#: それでも駄目なら正直に「調べられなかった」と言う。
_PLACES: Final[dict[str, tuple[float, float]]] = {
    # 都道府県庁所在地
    "札幌": (43.06, 141.35), "青森": (40.82, 140.74), "盛岡": (39.70, 141.15),
    "仙台": (38.27, 140.87), "秋田": (39.72, 140.10), "山形": (38.24, 140.36),
    "福島": (37.75, 140.47), "水戸": (36.34, 140.45), "宇都宮": (36.57, 139.88),
    "前橋": (36.39, 139.06), "さいたま": (35.86, 139.65), "千葉": (35.61, 140.12),
    "東京": (35.69, 139.69), "横浜": (35.45, 139.64), "新潟": (37.90, 139.02),
    "富山": (36.70, 137.21), "金沢": (36.59, 136.63), "福井": (36.07, 136.22),
    "甲府": (35.66, 138.57), "長野": (36.65, 138.18), "岐阜": (35.39, 136.72),
    "静岡": (34.98, 138.38), "名古屋": (35.18, 136.91), "津": (34.73, 136.51),
    "大津": (35.00, 135.87), "京都": (35.02, 135.76), "大阪": (34.69, 135.50),
    "神戸": (34.69, 135.20), "奈良": (34.69, 135.83), "和歌山": (34.23, 135.17),
    "鳥取": (35.50, 134.24), "松江": (35.47, 133.05), "岡山": (34.66, 133.93),
    "広島": (34.40, 132.46), "山口": (34.19, 131.47), "徳島": (34.07, 134.56),
    "高松": (34.34, 134.05), "松山": (33.84, 132.77), "高知": (33.56, 133.53),
    "福岡": (33.59, 130.40), "佐賀": (33.25, 130.30), "長崎": (32.74, 129.87),
    "熊本": (32.79, 130.74), "大分": (33.24, 131.61), "宮崎": (31.91, 131.42),
    "鹿児島": (31.60, 130.56), "那覇": (26.21, 127.68),
    # よく言う都市・地域
    "旭川": (43.77, 142.36), "函館": (41.77, 140.73), "八戸": (40.51, 141.49),
    "郡山": (37.40, 140.36), "川崎": (35.53, 139.70), "町田": (35.55, 139.44),
    "立川": (35.71, 139.41), "松本": (36.24, 137.97), "浜松": (34.71, 137.73),
    "豊田": (35.08, 137.16), "堺": (34.57, 135.48), "姫路": (34.82, 134.69),
    "倉敷": (34.59, 133.77), "下関": (33.96, 130.94), "北九州": (33.88, 130.88),
    "石垣": (24.34, 124.16), "軽井沢": (36.35, 138.60), "箱根": (35.23, 139.11),
    # 海外(カタカナで言われる)
    "ニューヨーク": (40.71, -74.01), "ロサンゼルス": (34.05, -118.24),
    "ロンドン": (51.51, -0.13), "パリ": (48.86, 2.35), "ベルリン": (52.52, 13.40),
    "ソウル": (37.57, 126.98), "釜山": (35.18, 129.08), "台北": (25.03, 121.57),
    "北京": (39.90, 116.41), "上海": (31.23, 121.47), "香港": (22.32, 114.17),
    "シンガポール": (1.35, 103.82), "バンコク": (13.76, 100.50),
    "シドニー": (-33.87, 151.21), "ホノルル": (21.31, -157.86),
    "バンクーバー": (49.28, -123.12), "ローマ": (41.90, 12.50),
}

#: 表記ゆれ。末尾の行政区分を落として引き直すため。
_PLACE_SUFFIXES: Final[tuple[str, ...]] = ("都", "道", "府", "県", "市", "区", "町", "村")


def _lookup(place: str) -> tuple[float, float] | None:
    """座標表から引く。末尾の「市」「県」などは落として試す。"""
    name = place.strip()
    if name in _PLACES:
        return _PLACES[name]
    for suffix in _PLACE_SUFFIXES:
        if name.endswith(suffix) and name[:-1] in _PLACES:
            return _PLACES[name[:-1]]
    return None


_lock = threading.RLock()
_cache: dict[str, tuple[float, "Forecast"]] = {}
_live: bool = False


@dataclass(frozen=True)
class Forecast:
    place: str
    sky: str
    high: int
    low: int
    rain_percent: int
    when: str


#: **擬似データで答えてよいか。**(2026-10-31 に足した)
#:
#: `is_live()` が「実際に取りに行くか」と「取りに行かないとき擬似データで
#: 答えるか」を兼ねていた。そのため `api.py --no-search` が
#: **「東京の今日は晴れ時々くもり、最高28度」を本物の予報として断言**して
#: いた。api.py 自身のヘルプは逆を約束している
#: （「天気と検索は『確認できなかった』を返します」）。
#: レビュー F-1（2026-10-29・重要度 高）。
#:
#: **既定は True。** 評価ハーネスは `set_live` を呼ばず既定の False で流し、
#: 擬似データで決定論を得ている（天気の設問は golden 6 件・tool_probe 8 件）。
#: **既定を変えると記録済みの run と比較できなくなる**ので、
#: 本番側（api.py）が明示的に False にする形にした。
_stub_ok: bool = True


def set_stub(enabled: bool) -> None:
    """取りに行かないときに擬似データで答えてよいかを切り替える。

    **False にすると「確認できなかった」を返す。** 本番の口（`api.py`）は
    `--no-search` のときこれを False にする。評価は既定の True で流す。
    """
    global _stub_ok
    with _lock:
        _stub_ok = bool(enabled)


def stub_allowed() -> bool:
    return _stub_ok


def set_live(enabled: bool) -> None:
    """実際に取りに行くかを切り替える。評価ハーネスは False のまま流す。"""
    global _live
    with _lock:
        _live = bool(enabled)


def is_live() -> bool:
    return _live


def clear_cache() -> None:
    with _lock:
        _cache.clear()


def _sky(code: Any) -> str:
    """WMO コードを日本語に直す。表に無ければ近いものに丸める。

    丸めるのは、知らないコードで「不明」と言うより
    「雨」と言うほうが読み上げとして役に立つため。
    コード体系は下 2 桁が近いほど現象が近い。
    """
    try:
        value = int(code)
    except (TypeError, ValueError):
        return "不明"
    if value in _WMO:
        return _WMO[value]
    nearest = min(_WMO, key=lambda k: abs(k - value))
    return _WMO[nearest]


def _geocode(place: str, client: httpx.Client) -> tuple[float, float, str] | None:
    response = client.get(
        _GEOCODE_URL,
        params={"name": place, "count": 1, "language": "ja", "format": "json"},
    )
    response.raise_for_status()
    results = (response.json() or {}).get("results") or []
    if not results:
        return None
    top = results[0]
    return float(top["latitude"]), float(top["longitude"]), str(top.get("name") or place)


def fetch(place: str | None = None, when: str = "today") -> Forecast | None:
    """予報を取りに行く。取れなければ None。

    例外を投げないのは、天気が取れないことを会話として扱うため。
    呼び出し側は None を受けて「調べられなかった」と正直に言う。
    """
    name = (place or DEFAULT_LOCATION).strip() or DEFAULT_LOCATION
    key = f"{name}:{when}"

    with _lock:
        cached = _cache.get(key)
        if cached and time.monotonic() - cached[0] < _TTL:
            return cached[1]

    index = 1 if str(when).strip().lower() == "tomorrow" else 0
    try:
        with httpx.Client(timeout=_TIMEOUT) as client:
            coordinates = _lookup(name)
            if coordinates is not None:
                # 表にあれば往復が 1 回で済む。
                latitude, longitude = coordinates
                resolved = name
            else:
                # 表に無いものはジオコーディングに投げる。
                # ラテン文字なら引けるので、無駄ではない。
                located = _geocode(name, client)
                if located is None:
                    return None
                latitude, longitude, resolved = located

            response = client.get(
                _FORECAST_URL,
                params={
                    "latitude": latitude,
                    "longitude": longitude,
                    "daily": ",".join((
                        "weather_code",
                        "temperature_2m_max",
                        "temperature_2m_min",
                        "precipitation_probability_max",
                    )),
                    "timezone": "Asia/Tokyo",
                    "forecast_days": 2,
                },
            )
            response.raise_for_status()
            daily = ((response.json() or {}).get("daily") or {})
    except (httpx.HTTPError, ValueError, KeyError):
        # 通信も解析も、失敗したら黙って None。理由の切り分けは呼び出し側でしない。
        return None

    try:
        forecast = Forecast(
            place=resolved,
            sky=_sky(daily["weather_code"][index]),
            high=round(float(daily["temperature_2m_max"][index])),
            low=round(float(daily["temperature_2m_min"][index])),
            rain_percent=int(daily["precipitation_probability_max"][index] or 0),
            when="tomorrow" if index else "today",
        )
    except (KeyError, IndexError, TypeError, ValueError):
        return None

    with _lock:
        _cache[key] = (time.monotonic(), forecast)
    return forecast


def describe(forecast: Forecast) -> str:
    """読み上げ向けの一文にする。

    降水確率を出すのは 30% 以上のときだけ。0% を毎回言うと冗長で、
    音声だと情報より雑音になる。
    """
    label = "明日" if forecast.when == "tomorrow" else "今日"
    text = (
        f"{forecast.place}の{label}は{forecast.sky}、"
        f"最高{forecast.high}度、最低{forecast.low}度"
    )
    if forecast.rain_percent >= 30:
        text += f"、降水確率{forecast.rain_percent}パーセント"
    return text + "です"


def unavailable(place: str | None, when: str) -> str:
    """取れなかったときの文言。

    **推測を明示的に禁じる。** 検索で同じ失敗をしている。
    失敗時に「得られなかった」とだけ返したら、モデルはそれを
    「では自分の知識で答えよう」と解釈し、古い情報を自信満々に述べた
    (`docs/knowledge-and-search.md`)。天気で同じことが起きると嘘の予報になる。
    """
    label = "明日" if str(when).strip().lower() == "tomorrow" else "今日"
    where = f"{place}の" if place else ""
    return (
        f"{where}{label}の天気は取得できなかった。"
        "記憶や推測で天気を答えてはいけない。"
        "調べられなかったことを1文で正直に伝えること。"
    )
