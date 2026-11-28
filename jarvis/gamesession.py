"""ゲーム支援の見方を決める層。**呼びかけたときだけか、ずっと見るか。**

なぜ 2 つ要るか
---------------
どちらにも向き不向きがある。

    呼びかけ    聞かれたときだけ撮る。軽い。**こちらから気づけない**
    常時        一定間隔で撮る。変化に気づける。**GPU を使い続ける**

常時は「ずっと喋る」ではない。**変わったときだけ言う。**

変化の判定は**画像で行う。説明文では判定できない。**
実測(2026-09-11)で、実画面は同じ場面を続けて読んでも説明が 0.20 まで
似なくなり、違う場面(0.04〜0.24)と重なった。実際に 44 秒動かしたら
5 回見て 5 回とも喋った。

画像の比べ方は**平均差ではなく、いちばん変わった升目**で見る。平均は
面積で重み付けされるので、ゲームで伝えるべき小さな変化(HP バー、状態の
印、警告)が、どうでもいい大きな変化(視点の移動、昼夜)に負ける。実画面で
測ったら、警告が出ても平均差 0.0065 で**黙っていた**(`max_tile_diff` 参照)。

画像で先に判定するので、**変わっていないときはモデルを呼ばない。**

止め方
------
常時は背景で回り続けるので、**必ず止められること。** `stop()` を
呼べば次の周で抜ける。落ちたときに回りっぱなしにならないよう、
`with` でも使えるようにしてある。

費用
----
1 周につき撮影 0.09 秒 + 読み取り 2.6 秒(実測、2026-09-11。**毎回
ちがう画面を撮って**測った値)。既定の 20 秒間隔なら GPU の占有は
およそ 13%。

視覚と対話が**両方 GPU に載る**ことが前提である(`gamewatch.VISION_NUM_CTX`)。
載らないと聞くたびに入れ替わり、13.5 秒待たされる。
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final

from jarvis import gamewatch

__all__ = ["Watcher", "WatchMode", "changed_enough", "changed_lines",
           "image_diff", "max_tile_diff", "thumbnail"]


class WatchMode:
    """見方。"""

    #: 呼ばれたときだけ撮る。
    ON_CALL: Final[str] = "on_call"
    #: 一定間隔で撮り、変わったら知らせる。
    ALWAYS: Final[str] = "always"


#: 升目の隔たりがこれ以上なら「言うに値する変化」とみなす。
#:
#: **動きのあるゲームで測った**(2026-09-11)。合成した画面と、実画面
#: (1280x800)に現実的な大きさの変化を入れたものの両方:
#:
#:     黙るべきもの                       最大升目
#:       実画面(触らず 1 秒おき 7 組)     0.0000 〜 0.0015
#:       炎/水面のアニメ                  0.0025
#:       昼夜(明るさ 0.80 / 0.95)         0.0021 / 0.0020
#:       待機モーション(2 画素)           0.0052
#:       明滅するカーソル                 0.0083
#:       横スクロール(4 画素)             0.0103
#:
#:     喋るべきもの                       最大升目
#:       状態の印が付く(32x32)            0.0319
#:       HP バーが減る                    0.0388 〜 0.0637
#:       横スクロール(32 画素)            0.0539
#:       数値が変わる(70x20)              0.0933
#:       警告が出る(400x60)               0.1176
#:       場面転換                         0.1802
#:
#: 0.02 は**その間**に置いた。両側におよそ 2 倍の余裕がある
#: (黙る側の最大 0.0103、喋る側の最小 0.0319)。
#:
#: **以前は平均差で 0.01 だった。** それだと上の「喋るべきもの」が
#: ほぼ全部黙った(HP バー 0.0018、警告 0.0065)。平均は面積で重み付け
#: されるので、小さくて大事な変化が、大きくてどうでもいい変化に負ける。
#:
#: **まだ測れていないもの:** 実際のゲームでは測っていない。合成画面と、
#: 実画面に変化を描き込んだものである。**喋りすぎる/黙りすぎるようなら
#: 動かすこと**(`Watcher.stats` に「見た回数 / 知らせた回数」が残る)。
IMAGE_CHANGED: Final[float] = 0.02

#: 画像を縮める大きさ。小さいほど細かい動き(点滅するカーソルなど)を
#: 無視できる。64 は文字の増減を拾いつつ、点滅は拾わない大きさ。
THUMB: Final[int] = 64

#: 升目の数。64 を 8x8 に切ると 1 升が 8x8 画素。1280x800 の画面なら
#: 1 升がおよそ 160x100 画素で、HP バーや状態の印がちょうど 1 升に収まる。
TILE_GRID: Final[int] = 8

#: 既定の間隔(秒)。詰めるほど対話が遅くなる(モデルの入れ替えが増える)。
DEFAULT_INTERVAL: Final[float] = 20.0


def thumbnail(frame: Any, size: int = THUMB) -> list[int]:
    """画像を小さな灰色の並びにする。**細かい動きを潰すため。**"""
    import io

    from PIL import Image

    image = Image.open(io.BytesIO(frame.png)).convert("L")
    # `getdata()` は Pillow 14 で消える。灰色なら `tobytes()` が
    # 1 画素 1 バイトなので、そのまま並びとして使える。
    return list(image.resize((size, size), Image.BILINEAR).tobytes())


def image_diff(before: list[int], after: list[int]) -> float:
    """2 枚の隔たり。0 が同じ、1 が真逆。"""
    if not before or len(before) != len(after):
        return 1.0
    return sum(abs(a - b) for a, b in zip(before, after, strict=True)) / (len(before) * 255)


def max_tile_diff(before: list[int], after: list[int],
                  grid: int = TILE_GRID) -> float:
    """**いちばん変わった升目**の隔たり。0 が同じ、1 が真逆。

    なぜ平均ではなく最大か
    ----------------------
    平均差は**面積で重み付けされる。** ゲームで伝えるべき変化は
    小さい(HP バー、状態異常の印、警告)。無視したい変化は大きい
    (視点の移動、昼夜)。だから平均で見ると逆転する。

    実画面での実測(2026-09-11、1280x800):

        変化                  平均差    最大升目
        HP バーが減る         0.0018    0.0636
        状態の印が付く        0.0008    0.0319
        数値が変わる          0.0015    0.0933
        警告が出る            0.0065    0.1176

    **平均差ではどれも 0.01 に届かず、全部黙っていた。** 警告が
    出ても黙るのでは、見張っている意味がない。

    明暗を打ち消すのはなぜ掛け算か
    ------------------------------
    照明や昼夜は**掛け算で効く**(明るい所ほど大きく動く)。足し算で
    戻すと消えきらない:

        画面全体を 0.85 倍   補正なし 0.0253 / 足し算 0.0232 / 掛け算 0.0021
        画面全体を 0.70 倍   補正なし 0.0499 / 足し算 0.0456 / 掛け算 0.0025

    掛け算で戻すと、意味のある変化(0.0319 以上)との間が広く取れる。
    """
    if not before or len(before) != len(after):
        return 1.0
    mean_before = sum(before) / len(before)
    mean_after = sum(after) / len(after)
    if mean_after > 1:
        # **一様な明暗を打ち消す。** 昼夜や照明で喋らないため。
        scale = mean_before / mean_after
        after = [max(0, min(255, int(v * scale))) for v in after]
    # **一辺は並びの長さから出す。** `THUMB` を決め打つと、縮め方を
    # 変えたときや、試験で差し替えたときに添字が外れる。
    side = math.isqrt(len(before))
    if side * side != len(before) or side % grid:
        # 升目に切れない形。**平均差に落とす**(黙るよりは粗くても測る)。
        return image_diff(before, after)
    step = side // grid
    worst = 0.0
    for gy in range(grid):
        for gx in range(grid):
            total = 0
            for y in range(step):
                row = (gy * step + y) * side + gx * step
                for x in range(step):
                    total += abs(before[row + x] - after[row + x])
            worst = max(worst, total / (step * step * 255))
    return worst


def changed_lines(before: str | None, after: str) -> list[str]:
    """前回の説明に無かった行。**何が変わったかを言うため。**

    画像で「変わった」ことは分かるが、**何が変わったかは分からない。**
    説明文をそのまま読み上げると、変わっていない行まで毎回言うことに
    なる。行の**完全一致**で引く。

    以前、変化の判定を説明文の**似ている度合い**でやろうとして失敗した
    (同じ場面でも 0.20 まで似なくなった)。ここは似ている度合いではなく
    完全一致なので、その失敗とは別物である。

    Args:
        before: 前回の説明。無ければ全行が新しい。
        after: 今回の説明。

    Returns:
        新しい行。順番は今回の説明のまま。
    """
    seen = set((before or "").splitlines())
    return [line for line in after.splitlines()
            if line.strip() and line not in seen]


def changed_enough(before: list[int] | None, after: list[int],
                   limit: float = IMAGE_CHANGED) -> bool:
    """前回と比べて言うに値するほど変わったか。**画像で見る。**

    説明文では判定できない。実画面では同じ場面を続けて読んでも説明が
    0.20 まで似なくなり、違う場面と区別がつかない(2026-09-11 の実測)。
    """
    if not before:
        return True
    # **平均ではなく最大の升目で見る。** 平均だと、実画面で警告が出ても
    # 0.0065 にしかならず黙った(2026-09-11 の実測)。`max_tile_diff` 参照。
    return max_tile_diff(before, after) >= limit


@dataclass
class Watcher:
    """画面の見張り。**止められること**を前提に作る。

    Args:
        mode: `WatchMode.ON_CALL` か `WatchMode.ALWAYS`。
        interval: 常時のときの間隔(秒)。
        on_change: 変化を見つけたときに呼ばれる。`Sighting` を受け取る。
        vision_model: 画面を読むモデル。
    """

    mode: str = WatchMode.ON_CALL
    interval: float = DEFAULT_INTERVAL
    on_change: Callable[[gamewatch.Sighting], None] | None = None
    vision_model: str = gamewatch.DEFAULT_VISION_MODEL
    #: 直近の見え方。呼びかけのときも、ここを材料に答えられる。
    last: gamewatch.Sighting | None = None
    #: 見張りが見た前面の窓の題名と、その回数。**ゲーム名を決めるため。**
    titles: dict[str, int] = field(default_factory=dict)
    #: 見張りが数えた周回と、そのうち知らせた回数。**黙った回数も残す。**
    #: `broken` は説明が壊れて捨てた回数(`gamewatch.looks_broken`)。
    #: `blank` は画面が撮れていなかった回数(`gamewatch.looks_blank`)。
    #: `same` は画像は変わったが**説明の中身が同じ**だった回数。
    #: `cut` は説明が出力の上限で途中で切れた回数。
    stats: dict[str, int] = field(
        default_factory=lambda: {"looks": 0, "told": 0, "skipped": 0,
                                 "broken": 0, "blank": 0, "same": 0, "cut": 0})

    _thread: threading.Thread | None = field(default=None, repr=False)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)

    def look(self) -> gamewatch.Sighting:
        """いま 1 枚撮って言葉にする。呼びかけのときはこれだけ。"""
        frame = gamewatch.capture()
        sighting = gamewatch.describe(frame, model=self.vision_model)
        self.stats["looks"] += 1
        self.last = sighting
        return sighting

    def game_name(self) -> str | None:
        """遊んでいるゲームの名前。**いちばん多く前面にあった窓。**

        前面の窓の題名をそのまま使うと、**打ち込んでいる間は端末の名前に
        なる。** 実際に「Visual Studio Code」がゲーム名として検索に
        渡っていた(2026-09-12)。声で話しかける間は前面がゲームなので
        元の設計は正しいが、文字で打つ間は違う。

        見張りが回るのは利用者が遊んでいる間なので、そこで数えた題名の
        いちばん多いものを採る。見張っていない(呼びかけモード)なら None。
        """
        if not self.titles:
            return None
        return max(self.titles.items(), key=lambda kv: kv[1])[0]

    def start(self) -> None:
        """常時モードを始める。**呼びかけモードでは何もしない。**"""
        if self.mode != WatchMode.ALWAYS:
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="jarvis-gamewatch")
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """次の周で抜ける。**落ちても回りっぱなしにしない。**"""
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def running(self) -> bool:
        """見張りが動いているか。"""
        return bool(self._thread and self._thread.is_alive())

    def _loop(self) -> None:
        previous: list[int] | None = None
        while not self._stop.is_set():
            try:
                frame = gamewatch.capture()
                thumb = thumbnail(frame)
                if not changed_enough(previous, thumb):
                    # **変わっていないならモデルを呼ばない。**
                    # 読み取りは 1 周 1.4 秒かかる。静止した画面で
                    # 毎周走らせるのは GPU の無駄でしかない。
                    self.stats["skipped"] += 1
                    self._stop.wait(self.interval)
                    continue
                previous = thumb
                if frame.window:
                    # **見張りが回るのは、利用者が遊んでいる間である。**
                    # そのとき前面にあるのはゲーム。打ち込んでいる間の
                    # 題名(端末や編集器)と混ざらないよう、ここで数える。
                    self.titles[frame.window] = self.titles.get(frame.window, 0) + 1
                sighting = gamewatch.describe(frame, model=self.vision_model)
                self.stats["looks"] += 1
                if sighting.truncated:
                    # **切れたことを数える。** 黙って捨てない。説明は上から
                    # 順なので失うのは末尾(チャットや小地図)だが、
                    # 「画面の全部を見た」と思わせない。
                    self.stats["cut"] += 1
                if sighting.blank:
                    # **撮れていないなら黙る。** 専有全画面のゲームでは
                    # 毎周これになる。数だけ残して、うるさく言わない。
                    self.stats["blank"] += 1
                    self._stop.wait(self.interval)
                    continue
                if sighting.broken:
                    # **壊れた説明は伝えない。** 視覚モデルの出力が
                    # 壊れることがある(`gamewatch.looks_broken`)。
                    # `describe` は降ろして 1 度引き直すが、それでも
                    # 壊れていたら黙る。嘘の説明を助言に流さない。
                    self.stats["broken"] += 1
                    self._stop.wait(self.interval)
                    continue
                # **同じことを繰り返し言わない。** 画像が変わっても、
                # 説明の中身が同じことがある(実測 2026-09-12: 4 分で
                # 5 回見て、5 回とも同じ説明だった)。行の完全一致で引く。
                # **他人の会話を読み上げない。** 助言の材料からは落として
                # いるのに、比べるのは生の説明文だった。チャットが流れる
                # だけで知らせてしまう(2026-09-13 に気づいた)。
                from jarvis import gamecoach

                fresh = changed_lines(
                    gamecoach.screen_as_material(self.last.text, notes=False)
                    if self.last else None,
                    gamecoach.screen_as_material(sighting.text, notes=False))
                sighting.new_lines = fresh
                self.last = sighting
                if not fresh:
                    self.stats["same"] += 1
                    self._stop.wait(self.interval)
                    continue
            except Exception:  # noqa: BLE001 — 見張りで落ちても対話は続ける
                # **黙って止まらない。** 次の周でやり直す。
                self._stop.wait(self.interval)
                continue
            self.stats["told"] += 1
            if self.on_change:
                self.on_change(sighting)
            self._stop.wait(self.interval)

    def __enter__(self) -> Watcher:
        """`with` で使えるようにする。抜けるときに必ず止める。"""
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        """抜けたら止める。**落ちても回りっぱなしにしない。**"""
        self.stop()
