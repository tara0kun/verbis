"""A0 の縦切り: テキストで話しかけると、人格を保った Jarvis が道具を使い、声で返す。

音声入力(wake word と STT)はまだ無い。ここで先に通すのは
「人格 → 道具 → 発話」という縦の経路で、A1 でその手前に耳を足す。

起動時に必ずウォームアップするのは、B0 の実測でコールドロードに 52 秒かかったため。
最初の一言が 52 秒待ちになる体験は音声アシスタントとして成立しない。

使い方:
    python -m jarvis.cli
    python -m jarvis.cli --no-voice        # 音声なし(VOICEVOX 未起動でも動く)
    python -m jarvis.cli --speaker 13      # 話者を変える
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from typing import Any, Final

from jarvis import client as llm
from jarvis import journal
from jarvis import memory
from jarvis import timers
from jarvis import weather
from jarvis import tools as tool_mod
from jarvis import tts
from jarvis.persona import ASSISTANT_NAME, PERSONA_VERSION, SYSTEM_PROMPT
from jarvis.tools import TOOLS

__all__ = ["main", "run_turn"]

_HELP = """
コマンド
  /quit, /exit   終了
  /reset         会話履歴とタイマーを消す(覚えたことは残る)
  /bad [理由]    直前のやり取りを失敗として記録する
  /look          いま画面を見て助言する(--game のときだけ)
  /game          見張りの様子を見る(何回見て、何回知らせたか)
  /journal       記録の溜まり具合を見る
  /timers        動いているタイマーの残りを見る
  /memories [語] 覚えたことを番号つきで並べる(語で絞れる)
  /forget [語]   当たる記憶を並べる。消さない
  /forget id N   その1件だけ消す
  /forget yes    覚えたことを全部消す
  /voice on|off  読み上げの切り替え
  /speaker N     話者IDを変える (一覧は python -m jarvis.tts --list)
  /history       履歴の要約を表示
  /help          この表示
""".strip()


#: タイマーが鳴ったときの見た目。エスケープ列を直接埋めると
#: パッチや検索で壊しやすいので定数にしておく。
BELL_STYLE = "\x1b[33m⏰ "
RESET_STYLE = "\x1b[0m"


#: 履歴に残すメッセージ数の上限(system を除く)。
#:
#: 道具のやり取りを残すぶん履歴が伸びるので刈る。num_ctx は 4096 で、
#: system と道具スキーマだけで約 2100 トークン使う。音声用途の発話は短く、
#: 道具の結果も実測 11〜22 文字(web_search を除く)なので 24 で足りる。
MAX_HISTORY_MESSAGES = 24

#: 履歴に残す道具の結果の長さ。web_search だけが長くなりうる。
#: 結果はモデルがその場で要約済みなので、全文を持ち回る必要はない。
MAX_TOOL_RESULT_CHARS = 400


def _trim_history(history: list[dict[str, Any]]) -> None:
    """履歴を頭から捨てて上限に収める。system は必ず残す。

    tool メッセージが先頭に取り残されると、対応する assistant の tool_calls が
    無い宙ぶらりんの状態になる。そうなったら区切りまで捨てる。
    """
    for message in history:
        if message.get("role") == "tool":
            body = str(message.get("content") or "")
            if len(body) > MAX_TOOL_RESULT_CHARS:
                message["content"] = body[:MAX_TOOL_RESULT_CHARS] + "…"

    if len(history) - 1 <= MAX_HISTORY_MESSAGES:
        return
    head, rest = history[0], history[1:]
    rest = rest[-MAX_HISTORY_MESSAGES:]
    while rest and rest[0].get("role") == "tool":
        rest.pop(0)
    history[:] = [head, *rest]


#: 撮り直さなくてよい問いの印。**直前の答えについての問い**だけを挙げる。
#:
#: 以前は逆に「見直させる言葉」(いま/今/見て/画面/…)を挙げていた。
#: 語が無ければ見ない作りで、**見ない側に倒れていた。** 実測(2026-09-11)
#: で、見るべき 15 件のうち **8 件で見なかった**:
#:
#:     次はどこへ行く? / この敵の弱点は? / 敵は何体いる? / 何が起きた?
#:     どこに行けばいい? / 残りはどれくらい? / 誰と話してる? / next?
#:
#: **間違いの重さが非対称である。**
#:
#:     見るべきなのに見ない  古い画面で答える。**静かに間違える**
#:     見なくてよいのに見る  2.9 秒余計にかかる。**答えは合っている**
#:
#: 軽いほうの誤りを避けて重いほうを出していた。逆にしたら、見るべき
#: 15 件で見落とし 0、余計に見たのは 8 件中 1 件(「回復したほうが
#: いい?」)になった。
#:
#: 撮り直しの値段が下がったことも効いている。以前は読み取り 1.4 秒 +
#: 入れ替え 5 秒だったが、両方 GPU に載るようにしたので 2.9 秒で済む
#: (`gamewatch.VISION_NUM_CTX`)。
FOLLOW_UP_WORDS: Final[tuple[str, ...]] = (
    "なぜ", "どうして", "もっと", "詳しく", "ありがとう", "了解",
    "なるほど", "わかった", "分かった", "他の", "その", "さっき",
)


def wants_a_look(text: str) -> bool:
    """新しく画面を見るべき問いか。**既定は見る。**

    直前の答えについての問い(「なぜ?」「もっと詳しく」)だけ撮り直さない。
    """
    return not any(word in text for word in FOLLOW_UP_WORDS)


#: ゲーム中でも**家事の経路に回す**依頼の印。
#:
#: ゲームの助言は道具を検索だけに絞ってある(道具税)。そのため
#: 「3分後に教えて」に「3分後に復活します」と答えて、**タイマーを
#: 設定していなかった**(2026-09-13 の実測)。やっていないことを
#: やったように答えるのは、この repo がいちばん嫌う失敗である。
#:
#: 助言側に道具を足す案は測って捨てた。呼ぶようにはなるが、
#: **文字の多い場面で 24/24 -> 22/24、線 28/28 -> 27/28**(2 回とも再現)。
#: CLI は元から家事の経路を持っているので、そちらに回せば税は要らない。
#:
#: リスポーン待ちや復活時間の計測は**ゲームで普通の使い方**である。
HOME_WORDS: Final[tuple[str, ...]] = (
    "タイマー", "分後", "秒後", "分たったら", "分経ったら", "測って",
    "覚えておいて", "覚えて", "思い出して", "天気", "何時",
)


#: 画面を見ないと答えられない問いの印。**家事の語より強い。**
#:
#: 家事の語だけで振り分けたら、ゲームの問いが 4 通り誤って回った
#: (2026-09-13):
#:
#:     「何時までに倒す?」        「何時」に当たった
#:     「この天気だと戦いにくい?」 ゲーム内の天気なのに「天気」に当たった
#:     「敵の位置を覚えておいて」  「覚えて」に当たった
#:     「3分後の状況は?」         「分後」に当たった
#:
#: **画面を見ずに答えるほうが害が大きい**ので、画面の語があれば
#: ゲーム側に倒す。
SCREEN_WORDS: Final[tuple[str, ...]] = (
    "敵", "画面", "HP", "MP", "状況", "位置", "ボス", "味方", "アイテム",
    "装備", "倒", "進", "戦", "ここ", "この", "map", "マップ",
)


def wants_home(text: str) -> bool:
    """ゲーム中でも家事の経路で答えるべき依頼か。

    **画面は関係ない依頼だけ。** 「敵は何体?」のような画面の問いを
    こちらに回すと、画面を見ずに答えることになる。家事の語があっても、
    画面の語があればゲーム側に倒す(`SCREEN_WORDS`)。
    """
    if any(word in text for word in SCREEN_WORDS):
        return False
    return any(word in text for word in HOME_WORDS)


def swapping_warning(resident: list[str], chat_model: str,
                     vision_model: str) -> str:
    """入れ替わりが起きる状態なら、その旨を返す。起きないなら空。

    **2 つ載らない機械では黙って遅くなる。** ゲーム支援は視覚と対話を
    交互に呼ぶので、片方しか載らないと毎回入れ替わり、聞いてから返る
    までが 4.2 秒から 13.5 秒になる(2026-09-12 の実測)。**黙って遅いと、
    利用者は原因に辿り着けない。**

    取れなかったとき(空リスト)は黙る。**分からないことを警告にしない。**
    """
    if not resident:
        return ""
    have = {name.split(":")[0] for name in resident}
    need = {chat_model.split(":")[0], vision_model.split(":")[0]}
    if need <= have:
        return ""
    return (
        "視覚モデルと対話モデルが同時に載っていません。聞くたびに"
        f"入れ替わるので遅くなります(いま: {'/'.join(resident)})。"
        "VRAM が足りない場合は gamewatch.VISION_ON_CPU を True にすると"
        "入れ替わりは止まります(読み取りは遅くなります)"
    )


def game_summary(watcher: Any, game_name: str | None = None) -> str:
    """見張りの様子を 1 行で。**何も言わないときの理由を出す。**

    黙っている理由は 3 つあって、直し方が違う。

        撮れていない  専有全画面のゲーム。枠なしウィンドウにする
        変わっていない 正常。静止した画面でモデルを呼ばない作り
        壊れている    視覚モデルの出力が壊れた。降ろして引き直しても駄目
    """
    stats = getattr(watcher, "stats", {}) or {}
    mode = getattr(watcher, "mode", "?")
    name = game_name or (getattr(watcher, "game_name", lambda: None)()) or "(不明)"
    parts = [f"見方={mode}", f"ゲーム={name}"]
    if getattr(watcher, "interval", None):
        parts.append(f"間隔={watcher.interval:.0f}秒")
    parts.append(
        f"見た {stats.get('looks', 0)} / 知らせた {stats.get('told', 0)} / "
        f"変わらず飛ばした {stats.get('skipped', 0)} / "
        f"中身が同じ {stats.get('same', 0)} / 途中で切れた {stats.get('cut', 0)} / "
        f"撮れていない {stats.get('blank', 0)} / 壊れた {stats.get('broken', 0)}"
    )
    return "  ".join(parts)


def run_game_turn(
    watcher: Any,
    user_text: str,
    history: list[dict[str, Any]],
    voice: bool,
    speaker: int,
    show_timing: bool,
    live_search: bool = True,
    force_look: bool = False,
    game_name: str | None = None,
) -> None:
    """ゲーム支援の 1 ターン。画面を見て、助言する。

    **見たことと助言を分けて表示する。** 外した助言が「見間違い」なのか
    「判断違い」なのかを、利用者がその場で切り分けられるようにするため。
    """
    from jarvis import gamecoach

    sighting = watcher.last
    if force_look or sighting is None or wants_a_look(user_text):
        try:
            sighting = watcher.look()
        except Exception as exc:  # noqa: BLE001 — 画面が取れなくても会話は続ける
            print(f"\x1b[31m画面を見られませんでした: {type(exc).__name__}: {exc}\x1b[0m")
            sighting = None
        else:
            if show_timing:
                print(f"\x1b[2m見た {sighting.seconds:.1f}秒 "
                      f"({sighting.conditions.get('window') or '全画面'})\x1b[0m")
            if sighting.blank:
                # **撮れていないことを、読めなかったことと混ぜない。**
                # 直し方が違う。専有全画面(exclusive fullscreen)のゲームは
                # 撮れないので、枠なしウィンドウにしてもらう必要がある。
                print("\x1b[33m画面が撮れていません(ほぼ一色)。"
                      "ゲームが専有全画面だと撮れないことがあります。"
                      "枠なしウィンドウ(borderless)に変えてみてください\x1b[0m")
                sighting = None
            elif sighting.broken:
                # **壊れた説明は見せない。** 視覚モデルの出力が壊れることが
                # あり、降ろして引き直しても直らなければ材料にしない
                # (`gamewatch.looks_broken`)。画面抜きで答えるほうがまし。
                print("画面をうまく読めませんでした。画面なしで答えます")
                sighting = None
            else:
                # **切れたことを見せる。** 「画面の全部を見た」と思わせない。
                cut = "  \x1b[33m[上限で途中まで]\x1b[0m" if sighting.truncated else ""
                print(f"\x1b[2m{sighting.text[:200]}\x1b[0m{cut}")

    # **ゲーム名は「いま前面にある窓」ではない。** 打ち込んでいる間、前面に
    # あるのは端末である。実際に「Visual Studio Code」がゲーム名として検索に
    # 渡っていた(2026-09-12)。見張りが回るのは遊んでいる間なので、そこで
    # 数えた題名を優先する。明示された名前があればそれが最優先。
    game = game_name or getattr(watcher, "game_name", lambda: None)()
    if not game:
        game = sighting.frame.window if sighting and sighting.frame else None
    advice = gamecoach.advise(
        user_text,
        sighting_text=sighting.text if sighting else None,
        history=[m for m in history if m.get("role") in ("user", "assistant")][-6:],
        game=game,
        live_search=live_search,
    )
    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": advice.text})

    # **ゲームの往復も記録する。** 通常の対話は記録していたのに、ここだけ
    # 抜けていた(2026-09-11)。記録が無いと、遊んだ分のやり取りは
    # 丸ごと消える。「さっきのは違う」で印を付ける機能も効かない。
    #
    # **何を見て答えたかも残す。** 外した助言が「見間違い」なのか
    # 「判断違い」なのかは、説明文が無いと後から分けられない。
    previous = ""
    users = [m["content"] for m in history if m.get("role") == "user"]
    if len(users) >= 2:
        previous = users[-2]
    journal.record(
        user_text,
        advice.text,
        tools=list(advice.tools_used),
        previous_user=previous,
        saw=sighting.text if sighting else "",
    )

    tail = ""
    if advice.tools_used:
        tail = f" \x1b[2m[{'/'.join(advice.tools_used)}]\x1b[0m"
    if advice.truncated:
        # **途中で打ち切られた助言を、判断として読ませない。**
        tail += " \x1b[33m[道具の往復が上限で打ち切られました]\x1b[0m"
    print(f"\x1b[36mジャービス\x1b[0m: {advice.text}{tail}")
    if show_timing:
        print(f"\x1b[2m助言 {advice.seconds:.1f}秒\x1b[0m")
    if voice:
        # **聞ける分だけ喋る。** prompt の「1〜2文で答える」は守られない
        # ことがある(実画面で 6 問中 2 問が 120 字超え、最長 228 字)。
        # 全文は上に出ているので、聞き逃しても読める。
        #
        # **文ごとに流す。** 一括合成だと最初の音まで待たされる(実測、
        # 2026-09-11): 2 文で 1964ms -> 1231ms、4 文で 3173ms -> 1025ms。
        # 全体は少し伸びるが、体感を決めるのは最初の音が出る時刻。
        tts.speak_streaming(tts.excerpt(advice.text), speaker=speaker)


def run_turn(
    history: list[dict[str, Any]],
    user_text: str,
    model: str,
    voice: bool,
    speaker: int,
    show_timing: bool,
    tools: list[dict[str, Any]] | None = None,
    max_rounds: int = 3,
) -> dict[str, float]:
    """1 ターンを処理し、履歴を書き換えて所要時間を返す。

    Args:
        history: system を先頭に含む会話履歴。破壊的に更新する。
        user_text: ユーザー発話。
        model: Ollama のモデルタグ。
        voice: 読み上げるか。
        speaker: VOICEVOX のスタイル ID。
        show_timing: 内訳を表示するか。

    Returns:
        llm_ms / tts_ms / total_ms を持つ dict。
    """
    history.append({"role": "user", "content": user_text})

    def announce(name: str, _args: dict[str, Any]) -> None:
        """時間のかかる道具の前に一言置いて、無音の間を埋める。

        web_search は実測 1.1〜5.2 秒と変動が大きく、その間ずっと黙っていると
        止まったように聞こえる。人間の助手が「少々お待ちを」と言うのと同じ役割。
        """
        if name not in tool_mod.SLOW_TOOLS:
            return
        print("  \x1b[2mお調べします…\x1b[0m")
        if voice:
            try:
                tts.speak("お調べします。", speaker=speaker)
            except Exception:  # noqa: BLE001
                pass

    started = time.perf_counter()
    resp = llm.chat_with_tools(
        model, history, tools=tools or TOOLS, max_rounds=max_rounds, on_tool_start=announce
    )
    llm_ms = (time.perf_counter() - started) * 1000

    text = (resp.get("content") or "").strip()

    # **道具のやり取りごと履歴に残す。** 最終応答だけを残すと、モデルは自分が
    # 道具を呼んだ痕跡を見失い、「記憶を頼まれたら文だけ返す」という自分の前例を
    # 真似する。実測、4 件続けて覚えさせたときに remember_fact が呼ばれた回数:
    #
    #     最終応答だけ残す  v11 2/8   v2 4/8
    #     道具ごと残す      v11 8/8   v2 8/8
    #
    # つまり「保存せずに覚えましたと言う」のはモデルの欠陥ではなく、
    # **CLI が自分の道具呼び出しをモデルから隠していた**ことによる。
    history[:] = list(resp.get("messages") or history)
    history.append({"role": "assistant", "content": text})
    _trim_history(history)

    for call in resp.get("tool_calls") or []:
        args = ", ".join(f"{k}={v}" for k, v in (call.get("arguments") or {}).items())
        print(f"  \x1b[2m道具: {call['name']}({args}) -> {str(call.get('result'))[:60]}\x1b[0m")
    if resp.get("truncated"):
        print("  \x1b[33m道具の呼び出しが上限に達しました\x1b[0m")

    print(f"\x1b[36m{ASSISTANT_NAME}\x1b[0m: {text}")

    # この往復を記録する。**学習の的を想像ではなく実物にするため。**
    # 言い直しと道具の失敗はここで自動的に拾う。確実な印は `/bad` から付く。
    #
    # 直前の発話を history から取るのは、**言い直しかどうかは前の発話が要る**ため。
    # history は [system, user, assistant, user, assistant, ...] の並びなので、
    # いま追加した assistant と今回の user を飛ばした位置に前回の user がいる。
    previous = ""
    users = [m["content"] for m in history if m.get("role") == "user"]
    if len(users) >= 2:
        previous = users[-2]
    journal.record(
        user_text,
        text,
        tools=[c["name"] for c in (resp.get("tool_calls") or [])],
        tool_results=[str(c.get("result") or "") for c in (resp.get("tool_calls") or [])],
        previous_user=previous,
    )

    tts_ms = 0.0
    if voice and text:
        try:
            tts_ms = tts.speak_streaming(text, speaker=speaker)
        except Exception as exc:  # noqa: BLE001 - 音声が死んでも対話は続ける
            print(f"  \x1b[33m読み上げ失敗: {exc}\x1b[0m")

    total_ms = (time.perf_counter() - started) * 1000
    if show_timing:
        head = f"  \x1b[2mLLM {llm_ms:.0f}ms"
        if tts_ms:
            head += f" / 合成(先頭文) {tts_ms:.0f}ms / 最初の音まで {llm_ms + tts_ms:.0f}ms"
        print(head + f" / 合計 {total_ms:.0f}ms\x1b[0m")

    return {"llm_ms": llm_ms, "tts_ms": tts_ms, "total_ms": total_ms}


#: 声で「いまのは失敗だ」と印をつける言い方。**意図的に少なく、意図的に不自然。**
#:
#: なぜ要るか
#: ----------
#: `--wake`(ハンズフリー)では**スラッシュコマンドに到達できない**。
#: 分岐が `_wake_once()` -> `run_turn()` -> `continue` で閉じており、
#: `wait_for_wake` は無限マイクループなので **stdin を読む瞬間が無い**。
#: つまり `/bad` が原理的に打てない。
#:
#: `jarvis/journal.py` は `explicit` を「**いちばん確実な信号**」と位置づけ、
#: README は「次の学習データはここに溜まる実物から出る」と書いている。
#: **その信号が、既定の入口では発生し得なかった**(2026-09-05 に発覚)。
#:
#: なぜ短い相槌を入れないか
#: ------------------------
#: 「だめ」「違う」だけにすると、**普通の会話で誤爆する**。
#: 「今日はだめだったよ」「それは違うと思う」は失敗の申告ではない。
#: 誤爆すると正常な往復が失敗として記録され、
#: **`explicit` が「いちばん確実」でなくなる。** 信号の価値そのものが壊れる。
#:
#: だから **「今の」で直前を指し、かつ否定する形**だけを見る。
#: 拾い漏らしはテキストモードの `/bad` で足せるが、誤爆は後から取り消せない。
_VOICE_BAD_PHRASES: Final[tuple[str, ...]] = (
    "今のだめ", "いまのだめ", "今のはだめ", "いまのはだめ",
    "今の違う", "いまの違う", "今のは違う", "いまのは違う",
    "今のなし", "いまのなし", "今のはなし", "いまのはなし",
    "今の失敗", "いまの失敗",
)


def _is_voice_bad(text: str) -> bool:
    """声で失敗の印をつけようとしているか。**句読点と空白は落として見る。**

    STT は「今のはだめ。」「いまのは、だめ」のように揺れる。
    """
    stripped = re.sub(r"[\s、。，．!?!?]", "", text)
    return any(stripped.startswith(p) for p in _VOICE_BAD_PHRASES)


def _mark_bad_by_voice(text: str, voice: bool, speaker: int) -> None:
    """直前の往復に印をつけ、**声でも返す。**

    黙って記録すると、誤爆したときに気づけない。
    `/bad` は画面に出るが、ハンズフリーでは画面を見ていない。
    """
    marked = journal.mark_last(note=text.strip())
    if marked is None:
        message = "記録が無いので印をつけられません。"
    else:
        message = "直前のやり取りを失敗として記録しました。"
    print(f"\x1b[2m{message} {marked.user[:30] if marked else ''}\x1b[0m")
    if voice:
        try:
            tts.speak(message, speaker=speaker)
        except Exception:  # noqa: BLE001 - 音声が死んでも記録は済んでいる
            pass


def _match_memories(needle: str) -> list[Any]:
    """語で絞る。**空なら全件。**

    照合は `memory.search`(SQL の LIKE)ではなく素朴な部分一致にする。
    `memory.py` が「照合規則を 2 つ持つと結果が食い違う」と書いているので、
    **人が読む一覧では、モデル側の bigram 照合とも SQL とも別の第 3 の規則を
    持ち込まない。** 見えている文字で引ける形が、人にとっては一番素直。
    """
    facts = memory.all_facts()
    if not needle:
        return facts
    return [f for f in facts if needle in f.fact or needle in f.subject]


def _format_memories(needle: str = "") -> str:
    """覚えていることを番号つきで並べる。番号は `/forget id N` に渡せる。"""
    if not memory.is_persistent():
        return "記憶は無効です(--no-memory)"
    hits = _match_memories(needle)
    if not hits:
        total = memory.count()
        if needle and total:
            return f"「{needle}」に当たる記憶はありません(全部で{total}件)"
        return "覚えていることはありません"
    head = f"「{needle}」に当たる記憶 {len(hits)}件" if needle else f"覚えていること {len(hits)}件"
    lines = [head]
    for f in hits:
        topic = f"[{f.subject}] " if f.subject else ""
        lines.append(f"  {f.id:>3}  {topic}{f.fact}  ({f.created})")
    lines.append("  1件だけ消すなら /forget id <番号>")
    return "\n".join(lines)


def _forget_command(text: str) -> str:
    """`/forget` の 3 つの形を捌く。

    **1 件だけ消す道が無かった。** 全消ししか無かったので、訂正するには
    覚えていること全部を捨てるしかなかった(`memory.forget` は実装済みで、
    どこからも呼ばれていなかった)。

        /forget            件数を見せて確認を求める(従来どおり)
        /forget yes        全部消す(従来どおり)
        /forget <語>       当たる記憶を番号つきで並べる。**消さない**
        /forget id <番号>  その 1 件だけ消す

    **語だけでは消さない。** 「父の誕生日」で 2 件当たったときにどちらを
    消すかは機械に決めさせない。番号を人が選ぶ。
    """
    if not memory.is_persistent():
        return "記憶は無効です(--no-memory)"
    rest = text.removeprefix("/forget").strip()
    known = memory.count()

    if rest.startswith("id"):
        raw = rest.removeprefix("id").strip()
        if not raw.isdigit():
            return "番号を指定してください(例: /forget id 3)"
        target = next((f for f in memory.all_facts() if f.id == int(raw)), None)
        if target is None:
            return f"番号 {raw} の記憶はありません。/memories で確認してください"
        memory.forget(target.id)
        return f"消しました: {target.fact}"

    if not known:
        return "覚えていることはありません"
    if rest == "yes":
        memory.clear(force=True)
        return f"覚えていた{known}件をすべて消しました"
    if rest:
        return _format_memories(rest)
    return (f"覚えていることが{known}件あります。\n"
            "  1件だけ消すなら  /forget <語> で候補を出す\n"
            "  すべて消すなら   /forget yes")


def _fresh_history() -> list[dict[str, Any]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}]


def _wake_once(
    mic: int | None, device: str, threshold: float | None, show_timing: bool,
    silence_seconds: float = 0.8,
) -> str:
    """wake word を待ち、続く発話を書き起こす。

    「ヘイ ジャービス」と言ってからそのまま用件を話す流れ。
    発話終了は無音の継続で自動判定するので、キーを押す必要がない。

    `silence_seconds` を引数にしてあるのは実測に基づく。
    2026-09-08 に経路を通しで測ったところ、**体感 1928 ミリ秒のうち
    800 ミリ秒がこの待ち時間**で、単一の項目として最大だった
    (STT 285 / LLM 463 / TTS 432)。**縮めるならここから。**
    ただし短くすると言い淀みで切れるので、既定は動かさない。

    Returns:
        書き起こしたテキスト。取れなければ空文字。
    """
    from jarvis import stt, wakeword

    kwargs = {} if threshold is None else {"threshold": threshold}
    print(f"\x1b[2m待機中… 「{wakeword.SUGGESTED_PHRASE}」\x1b[0m", end="", flush=True)
    try:
        detection = wakeword.wait_for_wake(device=mic, **kwargs)
    except KeyboardInterrupt:
        print("\r" + " " * 40 + "\r", end="")
        raise

    if not detection.detected:
        return ""

    print(f"\r\x1b[35m● どうぞ\x1b[0m \x1b[2m(score {detection.max_score:.2f})\x1b[0m" + " " * 20)
    # **マイクを開けている間は割り込みの読み上げを止める。** 見張りが
    # 背景から喋ると、その声を自分で聞き取って自分の言葉に答える。
    with tts.listening():
        audio = stt.record_until_silence(device=mic, silence_seconds=silence_seconds)
    if not len(audio):
        print("\x1b[33m聞き取れませんでした\x1b[0m")
        return ""

    result = stt.transcribe(audio, device=device)
    text = result.text.strip()
    if not text:
        print("\x1b[33m聞き取れませんでした\x1b[0m")
        return ""

    print(f"\x1b[32mあなた\x1b[0m: {text}")
    if show_timing:
        print(
            f"  \x1b[2m認識 {result.infer_ms:.0f}ms "
            f"(音声 {result.audio_s:.1f}s / 実時間比 {result.realtime_factor:.2f})\x1b[0m"
        )
    return text


def _listen_once(mic: int | None, device: str, show_timing: bool) -> str:
    """1 回ぶん録音して書き起こす。

    A1 の暫定形として Enter 区切りの push-to-talk にしている。
    wake word でハンズフリーにするのは、録音と認識が確実に動くと分かってから。

    Returns:
        書き起こしたテキスト。録音できなければ空文字。
    """
    from jarvis import stt

    print("\x1b[35m● 録音中…\x1b[0m 話し終えたら Enter", end="", flush=True)
    with tts.listening():          # **自分の声を聞き取らせない**
        audio = stt.record_until_enter(device=mic)
    if not len(audio):
        print("\r\x1b[33m録音できませんでした\x1b[0m" + " " * 20)
        return ""

    result = stt.transcribe(audio, device=device)
    text = result.text.strip()
    if not text:
        print("\r\x1b[33m聞き取れませんでした\x1b[0m" + " " * 20)
        return ""

    print(f"\r\x1b[32mあなた\x1b[0m: {text}" + " " * 20)
    if show_timing:
        print(
            f"  \x1b[2m認識 {result.infer_ms:.0f}ms "
            f"(音声 {result.audio_s:.1f}s / 実時間比 {result.realtime_factor:.2f})\x1b[0m"
        )
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=llm.DEFAULT_MODEL)
    parser.add_argument("--speaker", type=int, default=tts.DEFAULT_SPEAKER)
    parser.add_argument("--no-voice", action="store_true", help="読み上げをしない")
    parser.add_argument(
        "--no-memory", action="store_true",
        help="覚えたことをファイルに残さない(その場限りにする)",
    )
    parser.add_argument(
        "--memory-db", default="",
        help="記憶の保存先を差し替える(動作確認用。実データを触らずに試すため)",
    )
    parser.add_argument(
        "--journal", default="",
        help="会話の記録先(既定は logs/journal.jsonl)。失敗した会話を集める",
    )
    parser.add_argument(
        "--no-journal", action="store_true",
        help="会話を記録しない",
    )
    parser.add_argument("--no-timing", action="store_true", help="所要時間を表示しない")
    parser.add_argument("--no-search", action="store_true", help="実際のウェブ検索をしない")
    parser.add_argument(
        "--silence-seconds", type=float, default=0.8,
        help="話し終わりと判断する無音の長さ。**体感の最大項目**"
             "(2026-09-08 の実測で 1928 ミリ秒中 800)。短くすると言い淀みで切れる",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="開発用の道具を有効にする(git状態・テスト実行・ファイル読み・検索)",
    )
    parser.add_argument(
        "--dev-write",
        action="store_true",
        help="開発用の書き込み系も有効にする。--dev と併用。事故が起きうるので既定は無効",
    )
    parser.add_argument("--workspace", default=None, help="開発対象のリポジトリ")
    parser.add_argument(
        "--code-backend",
        default="local",
        choices=["local", "claude"],
        help="コード編集を担う頭脳。claude は課金とソースの外部送信を伴う",
    )
    parser.add_argument(
        "--game",
        action="store_true",
        help="ゲーム支援。画面を見て助言する。**どのゲームでも設定は要らない**",
    )
    parser.add_argument(
        "--game-watch",
        action="store_true",
        help="常時見張る(既定は呼びかけたときだけ)。--game と併用。"
             "変わったときだけ知らせる",
    )
    parser.add_argument(
        "--game-interval", type=float, default=20.0,
        help="常時見張るときの間隔(秒)。詰めるほど対話が遅くなる",
    )
    parser.add_argument(
        "--game-name", default="",
        help="ゲーム名(検索の手掛かり)。**普段は要らない**。"
             "常時モードなら前面の窓から自動で決める。"
             "文字で打つだけの使い方では、前面が端末になるので指定すると確実",
    )
    parser.add_argument("--keep-alive", default="30m", help="モデル常駐時間")
    parser.add_argument(
        "--listen",
        action="store_true",
        help="音声入力を有効にする(空Enterで録音開始、もう一度Enterで確定)",
    )
    parser.add_argument(
        "--wake",
        action="store_true",
        help="ハンズフリー。wake word を待ち受け、発話終了を自動判定する",
    )
    parser.add_argument(
        "--wake-threshold",
        type=float,
        default=None,
        help="wake word の検出閾値(既定は jarvis.wakeword の値)",
    )
    parser.add_argument("--mic", type=int, default=None, help="入力デバイス番号")
    parser.add_argument(
        "--stt-device", default="cuda", choices=["cuda", "cpu"], help="音声認識の実行先"
    )
    args = parser.parse_args(argv)

    # **音声と書き込みを同時に有効にしない。**(2026-10-29 のコードレビュー)
    #
    # `--dev --dev-write --wake` で起動すると、**聞き取った文がそのまま
    # 書き込み系の道具の実行につながる。** マイクは誤認識するし、同じ部屋の
    # テレビや会話でも鳴る。ウェイクワードの実測では、実在の語
    # (「サービス」「ベルト」)で誤起動する余地がまだ残っている。
    #
    # 書き込み系が既定で無効なので通常の起動では届かないが、
    # **「届かない」と「届く構成が作れない」は別**である。ここで断る。
    #
    # 押し釦式(`--listen`)なら人が話す瞬間を決めるので、組み合わせてよい。
    if getattr(args, "wake", False) and getattr(args, "dev_write", False):
        print("\x1b[31m--wake と --dev-write は同時に使えません。\x1b[0m\n"
              "聞き取った文がそのまま書き込み系の道具"
              "(ファイル編集・コマンド実行)に届くためです。\n"
              "  ハンズフリーのまま読むだけにする → --dev だけにする\n"
              "  書き込みも使う → --wake を外す(押し釦式の --listen は可)",
              file=sys.stderr)
        return 2

    # 対話では実検索を使う。評価ハーネスは既定の False のまま流し、
    # golden set の結果が日によって変わらないようにしている。
    tool_mod.set_live_search(not args.no_search)
    # 天気も実 API に繋ぐ。評価ハーネスは擬似データのまま流す。
    weather.set_live(True)

    # 開発用の道具は opt-in。常時有効にするとツール数が倍増してプレフィックスが変わり、
    # golden set のベースラインを取り直す必要が出る。日常会話の条件は動かさない。
    active_tools = list(TOOLS)
    rounds = 3
    if args.dev:
        from jarvis import devtools

        if args.workspace:
            try:
                devtools.set_workspace(args.workspace)
            except devtools.WorkspaceError as exc:
                print(f"\x1b[31m{exc}\x1b[0m", file=sys.stderr)
                return 1
        active_tools += devtools.READ_ONLY_DEV_TOOLS
        mode = "読み取りのみ"
        if args.dev_write:
            # 書き込み系はファイルとシェルに触る。音声の誤認識が事故になりうるので、
            # 明示的に指定されたときだけ載せる。
            active_tools += devtools.WRITE_DEV_TOOLS
            mode = "書き込みあり"
        # スキーマだけでなく実装も登録する。これを忘れると unknown tool になる。
        devtools.register(include_write=args.dev_write)

        # コード編集の頭脳を選ぶ。**既定のローカルで動く。**
        # 以前ここに「ローカルではエージェント的な編集ができなかった」と
        # 書いていたが、それは qwen2.5-coder:7b を1つ試しただけの一般化で、
        # 実測では qwen3.5:4b が課題12件中9件を通す(docs/devtools.md)。
        if args.code_backend == "claude":
            from jarvis import backends, codeagent

            codeagent.set_backend(backends.ClaudeBackend())
            print(
                "\x1b[33m  コード編集は Claude API を使います。"
                "呼び出しごとに課金され、対象のソースが外部に送られます\x1b[0m"
            )
        print(
            f"\x1b[2m開発モード({mode})。対象 {devtools.get_workspace()}\x1b[0m"
        )
        # 開発では「テストを流す → 読む → 直す → 確かめる」で 4 手以上が普通。
        # 通常の対話は 1 つ呼んで答えるので 3 で足りる。
        # 上限そのものは残す(呼び続けて止まらなくなるのを防ぐため)。
        rounds = 8

    voice = not args.no_voice
    if voice and not tts.is_engine_running():
        print("\x1b[33mVOICEVOX Engine が応答しないため、音声なしで起動します。\x1b[0m")
        print("\x1b[2m  起動: vv-engine\\run.exe を実行\x1b[0m")
        voice = False

    print(f"\x1b[2m{ASSISTANT_NAME} ({args.model}, persona={PERSONA_VERSION}) を起動しています…\x1b[0m")
    warm_started = time.perf_counter()
    try:
        llm.warmup(args.model, keep_alive=args.keep_alive)
    except Exception as exc:  # noqa: BLE001
        print(f"\x1b[31mモデルを読み込めませんでした: {exc}\x1b[0m", file=sys.stderr)
        print("\x1b[2m  Ollama が起動しているか確認してください\x1b[0m", file=sys.stderr)
        return 1
    warm_ms = (time.perf_counter() - warm_started) * 1000
    print(f"\x1b[2m準備完了 ({warm_ms:.0f}ms)\x1b[0m")

    # タイマーが鳴ったときに何をするかは cli が決める。
    # jarvis/timers.py は「時間が来たら渡された関数を呼ぶ」だけにしてあり、
    # 音声も VOICEVOX も知らない。おかげでタイマーのテストが速い。
    def announce(message: str) -> None:
        # 行頭に戻してから書く。入力待ちの行を壊さないため。
        print("\r" + BELL_STYLE + message + RESET_STYLE)
        if voice:
            tts.speak(message, speaker=args.speaker)

    timers.set_notifier(announce)

    # 失敗した会話を集める。**学習の的を想像ではなく実物にするため。**
    # 学習データを機械生成で6回作って一度も手書きを超えられなかったのは、
    # 発話をこちらで想像していたのが大きい。ここに溜まるのは実物。
    if args.no_journal:
        journal.set_path(None)
    else:
        journal.set_path(args.journal or journal.DEFAULT_PATH)
        stats = journal.summarize()
        if stats['failed']:
            print(f"\x1b[2m会話の記録: {stats['total']}件(うち失敗 {stats['failed']}件)\x1b[0m")

    # 記憶の保存先を決める。**既定は揮発**なので、対話で使うときだけ
    # ここでファイルに切り替える。評価ハーネスがうっかり実データを
    # 消さないようにするための設計(jarvis/memory.py の説明を参照)。
    if args.no_memory:
        print("\x1b[2m記憶はこのセッション限りです\x1b[0m")
    else:
        memory.set_db_path(args.memory_db or memory.DEFAULT_DB_PATH)
        known = memory.count()
        if known:
            print(f"\x1b[2m記憶を{known}件読み込みました\x1b[0m")

    hands_free = args.wake
    listening = args.listen or hands_free
    if listening:
        # 初回推論に 10 秒以上かかるため、ここで必ず温める。
        # これを省くと最初の一言だけ極端に待たされる。
        from jarvis import stt

        print("\x1b[2m音声認識を準備しています…\x1b[0m")
        try:
            stt_ms = stt.warmup(device=args.stt_device)
            print(f"\x1b[2m音声入力の準備完了 ({stt_ms:.0f}ms)。空Enterで録音開始。\x1b[0m")
        except Exception as exc:  # noqa: BLE001
            print(f"\x1b[33m音声認識を準備できませんでした: {exc}\x1b[0m")
            print("\x1b[2m  テキスト入力で続行します\x1b[0m")
            listening = hands_free = False

    if hands_free:
        from jarvis import wakeword

        print(
            f"\x1b[2mハンズフリー。「{wakeword.SUGGESTED_PHRASE}」と話しかけてください。"
            f"Ctrl+C で終了。\x1b[0m\n"
        )

    print("\x1b[2m/help でコマンド一覧。\x1b[0m\n")

    history = _fresh_history()
    # **長期記憶はここで消さない。** 残ることが永続化の目的である。
    # `jarvis.tools.reset_memory()` は評価ハーネスがケース間で呼ぶための関数で、
    # CLI が呼ぶと起動のたびに覚えたことが消える(実際に一度そうなっていた)。
    #
    # **タイマーも消さない。** 以前はここで `timers.clear()` していたので、
    # 「3分測って」と言って落として立ち上げ直すと**黙って消えていた。**
    # 記憶と同じで、既定は揮発・対話のときだけファイルに切り替える。
    if not args.no_memory:
        timers.set_store_path(timers.DEFAULT_STORE_PATH)
        for line in timers.restore():
            print(f"\x1b[2m{line}\x1b[0m")
            if voice:
                tts.speak(line, speaker=args.speaker)
        running = len(timers.active())
        if running:
            print(f"\x1b[2mタイマーを{running}件引き継ぎました\x1b[0m")

    watcher = None
    if args.game:
        from jarvis import gamesession, gamewatch

        usable, why = gamewatch.is_available()
        if not usable:
            # **黙って代替に落ちない。** 見えていないのに助言すると、
            # 利用者には「見えた上での判断」と区別がつかない。
            print(f"\x1b[31mゲーム支援を使えません: {why}\x1b[0m")
            return 1
        mode = (gamesession.WatchMode.ALWAYS if args.game_watch
                else gamesession.WatchMode.ON_CALL)

        def _tell(sighting: Any) -> None:
            """常時モードで、変わったときだけ知らせる。

            **声でも言う。** 常時モードは遊んでいる最中に気づくための
            ものなので、端末にしか出さないと届かない。遊んでいる人は
            画面を見ている。

            割り込みは `try_speak` で避ける。返答の最中なら**黙る**。
            待って喋ると、そのころには画面がまた変わっている。
            """
            # **差分は見張りが入れてくれる。** ここで持ち直すと、同じ状態を
            # 2 箇所で持つことになり、片方だけ直したときにずれる。
            new_lines = sighting.new_lines
            print(f"\x1b[35m画面が変わりました\x1b[0m: {sighting.text[:160]}")
            if not voice or not new_lines:
                return
            # **変わった行だけ言う。** 説明文をそのまま読むと、変わって
            # いない行まで毎回聞かされる。長い変化は頭だけ言う。
            said = "、".join(new_lines[:2])
            try:
                tts.try_speak(tts.excerpt(said, limit=60), speaker=args.speaker)
            except Exception as exc:  # noqa: BLE001 — 喋れなくても見張りは続ける
                print(f"\x1b[2m読み上げに失敗しました({type(exc).__name__})\x1b[0m")

        watcher = gamesession.Watcher(mode=mode, interval=args.game_interval,
                                      on_change=_tell)
        # **視覚モデルを先に温める。** ゲーム支援では画面を見るのが必ず先で、
        # 冷えた初回は 6.4 秒、温まっていれば 2.6 秒(2026-09-11 の実測)。
        #
        # **温めるときの文脈長を本番に合わせること。** 違うと最初の読み取りで
        # 載せ直しになり、温めた意味がなくなる(`gamewatch.VISION_NUM_CTX`)。
        warm_started = time.perf_counter()
        try:
            llm.warmup(gamewatch.DEFAULT_VISION_MODEL, keep_alive="10m",
                       num_ctx=gamewatch.VISION_NUM_CTX,
                       num_gpu=0 if gamewatch.VISION_ON_CPU else None)
        except Exception as exc:  # noqa: BLE001 — 温められなくても使える
            print(f"視覚モデルを温められませんでした({type(exc).__name__})")
        else:
            print(f"視覚モデルを温めました "
                  f"({time.perf_counter() - warm_started:.1f}秒)")
            warning = swapping_warning(llm.loaded_models(), args.model,
                                       gamewatch.DEFAULT_VISION_MODEL)
            if warning:
                print(f"\x1b[33m{warning}\x1b[0m")
        watcher.start()
        how = ("常時見張ります(変わったときだけ知らせます)"
               if args.game_watch else "呼びかけたときだけ画面を見ます")
        print(f"\x1b[2mゲーム支援: {how}。/look でその場で見ます\x1b[0m")

    while True:
        if hands_free:
            try:
                user_text = _wake_once(
                    args.mic, args.stt_device, args.wake_threshold,
                    not args.no_timing, args.silence_seconds,
                )
            except KeyboardInterrupt:
                print()
                break
            if not user_text:
                continue
            if _is_voice_bad(user_text):
                _mark_bad_by_voice(user_text, voice, args.speaker)
                continue
            try:
                if watcher is not None:
                    run_game_turn(
                        watcher, user_text, history, voice, args.speaker,
                        not args.no_timing, live_search=not args.no_search,
                        game_name=args.game_name or None,
                    )
                else:
                    run_turn(
                        history, user_text, args.model, voice, args.speaker,
                        not args.no_timing, active_tools, max_rounds=rounds,
                    )
            except Exception as exc:  # noqa: BLE001
                print(f"\x1b[31mエラー: {type(exc).__name__}: {exc}\x1b[0m")
                if history and history[-1]["role"] == "user":
                    history.pop()
            continue

        prompt = "\x1b[32mあなた\x1b[0m (空Enterで録音): " if listening else "\x1b[32mあなた\x1b[0m: "
        try:
            user_text = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        # 空 Enter を録音開始に使うのは対話端末のときだけ。
        # パイプ入力では空行が紛れ込むと意図せず録音が走り、
        # 周囲の音を拾って幻聴のような書き起こしが混ざる(実測で確認)。
        if not user_text and listening and sys.stdin.isatty():
            user_text = _listen_once(args.mic, args.stt_device, not args.no_timing)
            if not user_text:
                continue

        if not user_text:
            continue

        if user_text in ("/quit", "/exit"):
            break
        if user_text == "/look":
            if watcher is None:
                print("\x1b[2mゲーム支援が無効です(--game を付けて起動)\x1b[0m")
            else:
                run_game_turn(
                    watcher, "いまの画面はどんな状況?", history, voice,
                    args.speaker, not args.no_timing,
                    live_search=not args.no_search, force_look=True,
                    game_name=args.game_name or None,
                )
            continue
        if user_text == "/game":
            # **何も言わないときの理由が分かるように。** 撮れていないのか、
            # 変わっていないのか、壊れているのかで直し方が違う。
            if watcher is None:
                print("[2mゲーム支援が無効です(--game を付けて起動)[0m")
            else:
                print(f"[2m{game_summary(watcher, args.game_name or None)}[0m")
            continue
        if user_text == "/help":
            print(_HELP)
            continue
        if user_text == "/reset":
            # 会話履歴をリセットする命令であって、覚えたことを消す命令ではない。
            # 黙って長期記憶を消すのは、ユーザーが頼んでいない破壊的な操作。
            history = _fresh_history()
            timers.clear()
            print("\x1b[2m履歴とタイマーをリセットしました(覚えたことは残ります)\x1b[0m")
            continue
        if user_text.startswith("/bad"):
            # **いちばん確実な信号。** 自動の推定は外れるが、
            # 本人が「これは違う」と言ったものは外れない。
            note = user_text.removeprefix("/bad").strip()
            marked = journal.mark_last(note)
            if marked is None:
                print("\x1b[2m記録が無いので印をつけられません\x1b[0m")
            else:
                print(f"\x1b[2m直前のやり取りを失敗として記録しました: "
                      f"{marked.user[:30]}\x1b[0m")
            continue
        if user_text == "/journal":
            stats = journal.summarize()
            where = journal.get_path()
            print(f"\x1b[2m記録 {stats['total']}件 / 失敗 {stats['failed']}件 "
                  f"{stats['by_reason'] or ''}\x1b[0m")
            if where is None:
                print("\x1b[2m(記録は無効です)\x1b[0m")
            continue
        if user_text == "/timers":
            print(f"\x1b[2m{timers.summary()}\x1b[0m")
            continue
        if user_text.startswith("/memories"):
            # **中身が見えないと、間違って覚えた事実に気づけない。**
            # `list_memories` は音声向けに新しい順 3 件と残数しか言わないので、
            # 画面ではここで全部見せる。`/timers` があって `/memories` が
            # 無かったのは単なる作り忘れ。
            needle = user_text.removeprefix("/memories").strip()
            print(f"\x1b[2m{_format_memories(needle)}\x1b[0m")
            continue
        if user_text.startswith("/forget"):
            print(f"\x1b[2m{_forget_command(user_text)}\x1b[0m")
            continue
        if user_text == "/history":
            turns = (len(history) - 1) // 2
            print(f"\x1b[2m{turns} ターン / メッセージ {len(history)} 件\x1b[0m")
            continue
        if user_text.startswith("/voice"):
            arg = user_text.removeprefix("/voice").strip()
            if arg == "on" and not tts.is_engine_running():
                print("\x1b[33mVOICEVOX Engine が応答しません\x1b[0m")
                continue
            voice = arg == "on"
            print(f"\x1b[2m読み上げ: {'on' if voice else 'off'}\x1b[0m")
            continue
        if user_text.startswith("/speaker"):
            arg = user_text.removeprefix("/speaker").strip()
            if arg.isdigit():
                args.speaker = int(arg)
                print(f"\x1b[2m話者を {args.speaker} に変更\x1b[0m")
            else:
                print("\x1b[2m使い方: /speaker 13\x1b[0m")
            continue

        try:
            # **タイマーや時刻は家事の経路に回す。** ゲームの助言は道具を
            # 検索だけに絞っているので、頼まれても設定できない。以前は
            # 「3分後に復活します」と答えてタイマーを設定していなかった
            # (`HOME_WORDS` 参照)。助言側に道具を足す案は税が高くて捨てた。
            if watcher is not None and not wants_home(user_text):
                run_game_turn(
                    watcher, user_text, history, voice, args.speaker,
                    not args.no_timing, live_search=not args.no_search,
                    game_name=args.game_name or None,
                )
            else:
                run_turn(
                    history, user_text, args.model, voice, args.speaker,
                    not args.no_timing, active_tools, max_rounds=rounds,
                )
        except Exception as exc:  # noqa: BLE001 - 1 ターンの失敗で落とさない
            print(f"\x1b[31mエラー: {type(exc).__name__}: {exc}\x1b[0m")
            # 失敗したターンの user 発話を残すと、次のターンで壊れた履歴を送ることになる。
            if history and history[-1]["role"] == "user":
                history.pop()

    print(f"\x1b[2m{ASSISTANT_NAME} を終了します\x1b[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
