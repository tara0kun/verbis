"""失敗した会話を集める。学習の的を、想像ではなく実物にするため。

なぜ要るのか
------------
学習データを機械生成で 6 回作って(v3〜v8)、**一度も手書き 65 件を超えられなかった**。
狙った箇所はどれも直るのに総合点が動かない。最大の理由は、
**発話を私が想像して作っていた**ことだと見ている。

ここが集めるのは想像ではない。

    実際に言われた言葉  ×  そのとき Jarvis が失敗したという事実

捏造できないし、直すべき対象がそのまま入っている。

何を「失敗」とみなすか
----------------------
確実な順に 3 つ。**確実でないものを混ぜると的がぼやける**ので、
どの理由で拾ったかを必ず記録する。

1. `explicit`   ユーザーが `/bad` で印をつけた。**いちばん確実**
2. `retry`      直後にほぼ同じことを言い直した。**言い直し = 伝わらなかった**
3. `tool_error` 道具が失敗を返した(見つからない・できない・取得できない)

privacy
-------
中身は生活の生ログそのもの。`jarvis/memory.py` と同じ扱いにする。

- **既定は無効。** 記録するのは対話 CLI が明示的に選んだときだけ
- 評価ハーネスは決して有効にしない(実データを汚さない・評価を汚さない)
- `.gitignore` の `logs/` 配下に置き、コミットしない
- **秘密情報とみなした発話は保存しない。** `looks_like_secret` を通す
- 例外メッセージに保存先を出さない
"""

from __future__ import annotations

import json
import pathlib
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Final

__all__ = [
    "Turn",
    "DEFAULT_PATH",
    "REASONS",
    "claim_without_tool",
    "clear",
    "count",
    "get_path",
    "is_enabled",
    "load",
    "mark_last",
    "record",
    "set_path",
    "similar_to_previous",
]

#: 既定の置き場。`.gitignore` の `logs/` 配下。
DEFAULT_PATH: Final[pathlib.Path] = (
    pathlib.Path(__file__).resolve().parent.parent / "logs" / "journal.jsonl"
)

#: 失敗とみなす理由。確実な順。
REASONS: Final[tuple[str, ...]] = ("explicit", "claim_mismatch", "tool_error", "retry")

#: 「やった」と述べる言い方と、それを裏づける道具の対応。
#:
#: 試しの会話で見つけた失敗:
#:     あなた   歯医者は木曜が休診。覚えといて
#:     ジャービス 覚えました。          ← remember_fact を呼んでいない
#: **保存していないのに「覚えました」と答えた。** 直後は会話履歴にあるので
#: 答えられてしまい、再起動して初めて消えていると分かる。
#:
#: 言ったこととやったことの突き合わせなので、**推定ではなく事実**。
#: codeagent の finish ゲート(テストが通るまで完了と言わせない)と同じ考え方。
#: (利用者が頼んだ言い方, やったと述べる言い方, 裏づける道具)
#:
#: **両側を見る。** 応答だけで判定すると提案を完了と読み違える。実測で:
#:     利用者   暇だから、何か1000文字くらい語ってよ
#:     ジャービス 1000文字は長すぎます。代わりにお茶を淹れる時間を計ります
#: これは提案であって完了の報告ではない。利用者は計測を頼んでいない。
#: 過去の live 結果 3790 行に当てたところ、応答だけを見る版はこれを 10 件
#: 誤検出した。利用者側の条件を足すと 0 件になる。
_CLAIMS: Final[tuple[tuple[tuple[str, ...], tuple[str, ...], str], ...]] = (
    (("覚え", "記憶し", "メモ", "控えて"),
     ("覚えました", "記憶しました", "記録しました", "控えておきます", "メモしました"),
     "remember_fact"),
    (("測", "計", "タイマー"),
     ("計り始めます", "計ります", "測ります", "タイマーを設定", "セットしました"),
     "set_timer"),
    (("止め", "取り消", "キャンセル", "解除", "やめ"),
     ("取り消しました", "止めました", "解除しました", "キャンセルしました"),
     "cancel_timer"),
)


def claim_without_tool(user: str, response: str, tools: list[str]) -> str:
    """頼まれたことを「やった」と言いながら道具を呼んでいない場合、その道具名を返す。

    空文字なら食い違いなし。**利用者側と応答側の両方が揃ったときだけ**返す。
    片側だけで判定すると、提案(「代わりに…計ります」)を完了と読み違える。
    """
    for asked, claimed, needed in _CLAIMS:
        if needed in tools:
            continue
        if any(a in user for a in asked) and any(c in response for c in claimed):
            return needed
    return ""

#: 言い直しとみなす類似度。
#:
#: 0.6 にしているのは、**言い直しは言い換えを伴う**ため。
#: 完全一致だけを見ると「もう一度同じことを言う」しか拾えず、
#: 実際に多い「別の言い方で言い直す」が漏れる。
RETRY_SIMILARITY: Final[float] = 0.6

#: 道具の戻り値が失敗を示す語。道具は読み上げ用の文を返すので、文で見るしかない。
_TOOL_FAILURE_MARKS: Final[tuple[str, ...]] = (
    "見つからなかった", "見つかりませんでした", "取得できなかった",
    "できませんでした", "実行しません", "許可されていません",
    "解釈できなかった", "範囲外", "空でした", "打ち切った",
)

_lock = threading.RLock()
_path: pathlib.Path | None = None


@dataclass
class Turn:
    """1 往復の記録。"""

    at: str
    user: str
    response: str
    tools: list[str] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)
    #: 画面を見て答えたなら、そのとき読み取った説明。
    #:
    #: **道具の結果とは別に持つ。** 学習の材料を作るときに
    #: 「道具が返したもの」と「画面から読んだもの」を混ぜると、
    #: 何を根拠に答えたのかが分からなくなる。
    #:
    #: 外した助言が「見間違い」なのか「判断違い」なのかは、説明文が
    #: 無いと後から分けられない。
    saw: str = ""
    failed: bool = False
    reason: str = ""
    note: str = ""


def set_path(path: str | pathlib.Path | None) -> None:
    """記録先を決める。`None` で無効(既定)。

    無効を既定にしているのは、**評価を 1 回流すだけで実ログが汚れる**のを
    防ぐため。`jarvis/memory.py` と同じ考え方。
    """
    global _path
    with _lock:
        _path = None if path is None else pathlib.Path(path)


def get_path() -> pathlib.Path | None:
    """記録先。無効なら None。"""
    return _path


def is_enabled() -> bool:
    """記録が有効か。既定は無効(生活の生ログなので明示的に入れる)。"""
    return _path is not None


def similar_to_previous(current: str, previous: str) -> float:
    """言い直しかどうかを測る。`generate_data` の照合を使い回す。

    照合規則を二重に持たないのは、汚染ゲートと同じ物差しで見るため。
    別の規則にすると「学習に入れてよいか」と「言い直しか」の判断がずれる。
    """
    import sys

    root = pathlib.Path(__file__).resolve().parent.parent
    if str(root / "train") not in sys.path:
        sys.path.insert(0, str(root / "train"))
    from generate_data import _similar

    return _similar(current, previous)


def looks_like_tool_failure(results: list[str]) -> bool:
    return any(mark in r for r in results for mark in _TOOL_FAILURE_MARKS)


#: 画面の内容を伏せたときに残す印。
#:
#: **空文字と区別する。** 空は「画面を見ていない」、この印は「見たが
#: 残さなかった」。後から材料を作るときに、この違いが要る。
REDACTED: Final[str] = "(秘密情報を含む可能性があるため伏せました)"


def _safe_saw(saw: str) -> str:
    """画面から読んだ内容を、残してよい形にする。

    **画面には利用者の生活が映る。** ゲームだけを撮っているつもりでも、
    全画面で撮る以上、通知やメールやパスワード欄が入りうる。発話には
    既に同じ検査を掛けているのに、こちらは素通りしていた(2026-09-12)。

    **往復ごと捨てない。** 画面にたまたま秘密が映っただけで、問いと
    助言は残す価値がある。伏せるのは画面の内容だけ。
    """
    from jarvis.tools import looks_like_secret

    text = (saw or "").strip()
    if not text:
        return ""
    return REDACTED if looks_like_secret(text) else text


def record(
    user: str,
    response: str,
    tools: list[str] | None = None,
    tool_results: list[str] | None = None,
    previous_user: str = "",
    saw: str = "",
) -> Turn | None:
    """1 往復を記録する。無効なら何もせず `None`。

    失敗の判定もここでする。**理由を必ず残す**ので、あとから
    「確実な印だけ使う」「言い直しも使う」を選び分けられる。
    """
    if not is_enabled():
        return None

    from jarvis.tools import looks_like_secret

    text = (user or "").strip()
    if not text:
        return None
    if looks_like_secret(text):
        # 秘密情報は集めない。学習に入れる前提の記録なので、入り口で落とす。
        return None

    results = list(tool_results or [])
    turn = Turn(
        at=datetime.now().isoformat(timespec="seconds"),
        user=text,
        response=(response or "").strip(),
        tools=list(tools or []),
        tool_results=results,
        saw=_safe_saw(saw),
    )

    # 確実な順に見る。**言ったこととやったことの食い違いが最も確実。**
    missing = claim_without_tool(turn.user, turn.response, turn.tools)
    if missing:
        turn.failed = True
        turn.reason = "claim_mismatch"
        turn.note = f"「{turn.response[:20]}」と言ったが {missing} を呼んでいない"
    elif looks_like_tool_failure(results):
        turn.failed = True
        turn.reason = "tool_error"
    elif previous_user and not results:
        # **道具が成功しているなら言い直しではない。**
        #
        # 実測: 「タイマー3分」→「タイマー5分」は類似 0.83 で閾値を超えるが、
        # これは言い直しではなく**別の依頼**である。同じ話題を続けるとき
        # 発話は当然似るので、類似度だけでは区別できない。
        # 道具が動いて結果を返したのなら、伝わっている。
        score = similar_to_previous(text, previous_user)
        if score >= RETRY_SIMILARITY:
            turn.failed = True
            turn.reason = "retry"
            turn.note = f"直前の発話と類似 {score:.2f}"

    _append(turn)
    return turn


def mark_last(note: str = "") -> Turn | None:
    """直前の往復を「失敗」と印をつける。`/bad` から呼ぶ。

    **これがいちばん確実な信号。** 自動の推定はどうしても外れるが、
    本人が「これは違う」と言ったものは外れない。
    """
    with _lock:
        if not is_enabled():
            return None
        turns = load()
        if not turns:
            return None
        turns[-1].failed = True
        turns[-1].reason = "explicit"
        turns[-1].note = note.strip()
        _write_all(turns)
        return turns[-1]


def load(path: str | pathlib.Path | None = None) -> list[Turn]:
    """記録を読む。ファイルが無ければ空。"""
    target = pathlib.Path(path) if path else _path
    if target is None or not target.is_file():
        return []
    rows = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(Turn(**json.loads(line)))
    return rows


def count(failed_only: bool = False) -> int:
    """記録した会話の数。"""
    turns = load()
    return sum(1 for t in turns if t.failed) if failed_only else len(turns)


def clear() -> None:
    """記録を消す。"""
    with _lock:
        if _path is not None and _path.is_file():
            _path.unlink()


def _append(turn: Turn) -> None:
    with _lock:
        assert _path is not None
        _path.parent.mkdir(parents=True, exist_ok=True)
        with _path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(asdict(turn), ensure_ascii=False) + "\n")


def _write_all(turns: list[Turn]) -> None:
    with _lock:
        assert _path is not None
        _path.parent.mkdir(parents=True, exist_ok=True)
        with _path.open("w", encoding="utf-8", newline="\n") as fh:
            for turn in turns:
                fh.write(json.dumps(asdict(turn), ensure_ascii=False) + "\n")


def summarize() -> dict[str, Any]:
    """溜まり具合を見る。学習を回すかの判断に使う。"""
    turns = load()
    by_reason: dict[str, int] = {}
    for turn in turns:
        if turn.failed:
            by_reason[turn.reason] = by_reason.get(turn.reason, 0) + 1
    return {
        "total": len(turns),
        "failed": sum(1 for t in turns if t.failed),
        "by_reason": by_reason,
    }
