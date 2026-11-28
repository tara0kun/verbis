"""タイマーを本当に鳴らす。

なぜ要るのか
------------
`set_timer` は B0 からずっとスタブで、「3分のタイマーを設定した」と
**答えるだけで時間が来ても何も起きなかった**。音声アシスタントで最も使う
機能がこれなので、鳴らないタイマーは機能が無いのと同じである。

設計
----
中身は「締切つきの登録簿 + 1 本の見張りスレッド」だけにしてある。
`threading.Timer` をタイマーごとに立てないのは、
取り消し・一覧・締切変更のたびにスレッドを起こし直すことになるため。

発火したときに何をするかは**この module では決めない**。
`set_notifier()` で渡された関数を呼ぶだけにして、
音声で言うのか画面に出すのかは呼び出し側(CLI)に委ねる。
こうしておくと、テストは音声も VOICEVOX も要らずに済む。

決定性
------
評価ハーネスは temperature 0 で決定的でなければならない。
そのため `set_timer` の**戻り値の文言は時刻に依存させない**。
「3分のタイマーを設定した」であって「14時03分に鳴らす」とは言わない。
締切の絶対時刻を文面に入れると、golden set の判定が実行時刻で揺れる。
"""

from __future__ import annotations

import itertools
import json
import pathlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final

__all__ = [
    "Timer",
    "add",
    "cancel",
    "cancel_all",
    "active",
    "clear",
    "set_notifier",
    "set_store_path",
    "get_store_path",
    "restore",
    "peek",
    "start",
    "stop",
]

#: 保存先の既定。**既定では保存しない**(`None`)。
#:
#: 評価ハーネスもテストも同じ process で何度も add/clear する。
#: 既定で書き込むと、**評価を 1 回流すだけで実物のタイマーが消える**。
#: 記憶(`memory.py`)が `:memory:` を既定にしているのと同じ理由。
#: 実際に使うのは CLI と API で、そこで明示的に指す。
DEFAULT_STORE_PATH: Final[pathlib.Path] = (
    pathlib.Path(__file__).resolve().parent.parent / "data" / "timers.json"
)
_store_path: pathlib.Path | None = None

#: 見張りスレッドが起きる間隔(秒)。
#:
#: 1 秒にしているのは、分単位のタイマーに対して十分な精度でありながら、
#: 待機中の CPU をほとんど使わないため。ミリ秒精度は用途上要らない。
_TICK: Final[float] = 1.0

_lock = threading.RLock()
_timers: dict[int, "Timer"] = {}
_ids = itertools.count(1)
_notifier: Callable[[str], None] | None = None
_worker: threading.Thread | None = None
_stop_event = threading.Event()


@dataclass
class Timer:
    """1 本のタイマー。

    Attributes:
        id: 取り消しに使う番号。
        minutes: 設定された長さ(分)。読み上げ文に使う。
        label: 用途。「パスタ」など。取り消しの手がかりにもなる。
        deadline: `time.monotonic()` 基準の締切。
            壁時計ではなく単調増加時計を使うのは、
            夏時間や時刻同期でシステム時刻が飛んでも狂わせないため。
        wall_deadline: `time.time()` 基準の締切。**保存用。**
            単調増加時計は process をまたげないので、
            再起動して読み直すにはこちらが要る。
    """

    id: int
    minutes: int
    label: str | None
    deadline: float
    #: 壁時計(epoch 秒)の締切。**保存と復元にはこちらを使う。**
    #: `deadline` は単調増加時計なので、process をまたぐと意味を失う。
    #: 保存していなかった頃は、再起動でタイマーが**黙って消えていた。**
    wall_deadline: float = field(default=0.0, compare=False)
    fired: bool = field(default=False, compare=False)

    def remaining_seconds(self, now: float | None = None) -> float:
        return max(0.0, self.deadline - (time.monotonic() if now is None else now))

    def message(self) -> str:
        """鳴ったときに読み上げる一文。"""
        if self.label:
            return f"{self.label}の{self.minutes}分が経ちました。"
        return f"{self.minutes}分経ちました。"


def set_notifier(notifier: Callable[[str], None] | None) -> None:
    """発火時に呼ぶ関数を差し替える。

    音声で言うのか画面に出すのかをこの module が決めないための口。
    テストではここに記録用の関数を差し込む。
    """
    global _notifier
    with _lock:
        _notifier = notifier


def start() -> None:
    """見張りスレッドを起こす。多重に呼んでも 1 本しか立たない。"""
    global _worker
    with _lock:
        if _worker is not None and _worker.is_alive():
            return
        _stop_event.clear()
        # daemon にしているのは、対話を Ctrl+C で抜けたときに
        # タイマーがプロセスの終了を妨げないため。
        _worker = threading.Thread(target=_run, name="jarvis-timers", daemon=True)
        _worker.start()


def stop(timeout: float = 3.0) -> None:
    """見張りスレッドを止める。テストと終了処理のため。"""
    global _worker
    _stop_event.set()
    worker = _worker
    if worker is not None and worker.is_alive():
        worker.join(timeout=timeout)
    _worker = None


def add(minutes: int, label: str | None = None) -> Timer:
    """タイマーを登録し、見張りを起こす。"""
    with _lock:
        timer = Timer(
            id=next(_ids),
            minutes=int(minutes),
            label=(label or None),
            deadline=time.monotonic() + int(minutes) * 60,
            wall_deadline=time.time() + int(minutes) * 60,
        )
        _timers[timer.id] = timer
    _save()
    start()
    return timer


def cancel_all() -> list[Timer]:
    """動いているタイマーを全部取り消し、取り消したものを返す。

    なぜ要るか
    ----------
    `cancel()` は 1 本しか消さない。「全部止めて」と言われても 1 本しか
    消えないのに **「取り消しました」と答えるので、利用者は全部消えたと思う。**
    実測で 4/4 の言い方(全部止めて / タイマー全部消して /
    動いてるやつ全部キャンセル / 両方止めて)がすべて 3 本 -> 2 本だった。

    `clear()` との違いは、**取り消したものを返すこと**。
    何を止めたかを読み上げるのに要る。
    """
    with _lock:
        pending = active()
        for timer in pending:
            _timers.pop(timer.id, None)
    _save()
    return pending

def active(now: float | None = None) -> list[Timer]:
    """まだ鳴っていないタイマーを、締切が近い順に返す。"""
    with _lock:
        pending = [t for t in _timers.values() if not t.fired]
    return sorted(pending, key=lambda t: t.deadline)


def cancel(target: str | int | None = None) -> Timer | None:
    """タイマーを取り消す。取り消したものを返す。無ければ None。

    Args:
        target: 番号、または用途の一部。省略すると**最も締切が近いもの**を消す。
            省略時の挙動をこうしているのは、「さっきのタイマー止めて」が
            実際の言い方だから。番号を言う人はいない。
    """
    with _lock:
        pending = active()
        if not pending:
            return None

        chosen: Timer | None = None
        if target is None or (isinstance(target, str) and not target.strip()):
            chosen = pending[0]
        elif isinstance(target, int) or str(target).strip().isdigit():
            wanted = int(str(target).strip())
            chosen = next((t for t in pending if t.id == wanted), None)
        else:
            needle = str(target).strip()
            chosen = next((t for t in pending if t.label and needle in t.label), None)
            if chosen is None:
                chosen = next((t for t in pending if t.label and t.label in needle), None)

        if chosen is None:
            return None
        _timers.pop(chosen.id, None)
    _save()
    return chosen


def clear() -> None:
    """全部消す。テストと `/reset` のため。"""
    with _lock:
        _timers.clear()
    _save()


def set_store_path(path: str | pathlib.Path | None) -> None:
    """保存先を決める。`None` で保存しない。

    **既定は保存しない。** 評価もテストも同じ process で何度も
    add/clear するので、既定で書き込むと実物のタイマーが巻き添えになる。
    """
    global _store_path
    with _lock:
        _store_path = pathlib.Path(path) if path is not None else None


def get_store_path() -> str | None:
    """いまの保存先。保存しない設定なら `None`。"""
    with _lock:
        return str(_store_path) if _store_path is not None else None


def _save() -> None:
    """動いているタイマーを保存する。**保存しない設定なら何もしない。**

    保存に失敗してもタイマーの動作は止めない。書けないディスクや
    権限の問題で、鳴るはずのタイマーが鳴らなくなるほうが害が大きい。
    """
    with _lock:
        path = _store_path
        rows = [
            {
                "minutes": t.minutes,
                "label": t.label,
                "wall_deadline": t.wall_deadline,
            }
            for t in _timers.values()
            if not t.fired
        ]
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        pass


def peek() -> list[dict[str, object]]:
    """保存されているタイマーを、**登録せずに**読むだけ。

    ダッシュボードのように**別プロセスから覗く**ための口。
    `restore()` と違って自分の登録簿には入れないので、見張りも鳴らさない。

    実際にこれが無くて困っていた。ダッシュボードは `active()` を呼んで
    いたが、CLI とは別プロセスなので**常に 0 件**を表示していた。

    Returns:
        締切が近い順の [{label, minutes, remaining}]。過ぎたものは含めない。
    """
    with _lock:
        path = _store_path
    if path is None or not path.is_file():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(rows, list):
        return []

    now = time.time()
    out: list[dict[str, object]] = []
    for row in rows:
        try:
            wall = float(row["wall_deadline"])
            minutes = int(row["minutes"])
        except (KeyError, TypeError, ValueError):
            continue
        if wall <= now:
            continue
        out.append({
            "label": row.get("label") or "",
            "minutes": minutes,
            "remaining": round(wall - now),
        })
    return sorted(out, key=lambda r: r["remaining"])


def restore() -> list[str]:
    """保存してあるタイマーを読み直す。

    **過ぎていたものは、遅れたと言って知らせる。** 黙って捨てない。
    停止中に時間が来ていたことは、利用者にとって意味のある情報である。

    `set_notifier()` のあとに呼ぶこと。返り値は**過ぎていたぶんの文**で、
    呼び出し側が読み上げるか画面に出すかを決める。

    Returns:
        停止中に時間になっていたタイマーの読み上げ文。無ければ空。
    """
    with _lock:
        path = _store_path
    if path is None or not path.is_file():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(rows, list):
        return []

    now = time.time()
    late: list[str] = []
    revived = 0
    for row in rows:
        try:
            minutes = int(row["minutes"])
            wall = float(row["wall_deadline"])
        except (KeyError, TypeError, ValueError):
            continue
        label = row.get("label") or None
        if wall <= now:
            what = f"{label}の{minutes}分" if label else f"{minutes}分"
            late.append(f"{what}は、停止していた間に時間になっていました。")
            continue
        with _lock:
            timer = Timer(
                id=next(_ids),
                minutes=minutes,
                label=label,
                deadline=time.monotonic() + (wall - now),
                wall_deadline=wall,
            )
            _timers[timer.id] = timer
        revived += 1
    _save()
    if revived:
        start()
    return late


def _due(now: float) -> list[Timer]:
    with _lock:
        ready = [t for t in _timers.values() if not t.fired and t.deadline <= now]
        for timer in ready:
            timer.fired = True
            _timers.pop(timer.id, None)
    if ready:
        _save()
    return ready


def _run() -> None:
    while not _stop_event.is_set():
        for timer in _due(time.monotonic()):
            with _lock:
                notifier = _notifier
            if notifier is None:
                continue
            try:
                notifier(timer.message())
            except Exception:  # noqa: BLE001
                # 通知の失敗でタイマーの見張りごと落とさない。
                # 音声合成は VOICEVOX が落ちていれば普通に失敗する。
                pass
        _stop_event.wait(_TICK)


def summary(limit: int = 3) -> str:
    """動いているタイマーの残りを、読み上げ向けの一文にする。

    下書きは jarvis-v2-q4(このリポジトリで焼いたモデル)が書いた。
    構造は概ね正しく、論理に 2 か所の誤りがあったので人が直した。

      1. 1 本のタイマーを 2 回並べていた
      2. 分を切り捨てていた(締切 180 秒後は測る時点で 179.99 秒なので
         「2分59秒」になる。人は「あと3分」と言う)

    Args:
        limit: 何本まで読み上げるか。音声なので全部は読まない。

    Returns:
        読み上げられる一文。動いていなければその旨。
    """
    now = time.monotonic()
    pending = [t for t in active() if t.deadline > now]
    if not pending:
        return "動いているタイマーはありません"

    def phrase(timer: "Timer") -> str:
        remaining = timer.deadline - now
        if remaining < 60:
            # 1 分未満で「0分」と言われても分からない。秒で伝える。
            length = f"{max(1, round(remaining))}秒"
        else:
            # **四捨五入する。** 切り捨てると 180 秒が「2分59秒」になる。
            length = f"{round(remaining / 60)}分"
        return f"{timer.label}が{length}" if timer.label else length

    shown = [phrase(t) for t in pending[:limit]]
    text = "、".join(shown)
    if len(pending) > limit:
        text += f"、ほか{len(pending) - limit}件"
    return f"残りは{text}です"
