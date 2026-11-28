"""マイクを流しっぱなしにして**負例を貯め、言ったときだけ正例を切る**。

なぜこの形か
------------
合成音だけで学習したモデルは、学習中の計測で再現率 76〜81% なのに
**学習に出ていない声で測ると 0%**、偽陽性は 11.3 回/時だった
(2026-10-24 の実測)。「呼んでも鳴らず、呼んでいないのに鳴る」状態。

直すのに要るものが **2 種類あって、集め方が違う。**

  正例(「ねえヴェルビス」) … **その語を言わないと作れない。**
      会話を何時間録っても 1 本も増えない
  負例(それ以外の発話) ……… **普段の会話がそのまま使える。**
      いまは合成音の負例しかないので、偽陽性がここから来ている

だから**流しっぱなしで負例を貯めつつ、言ったときだけ正例を切る。**
利用者の指定(2026-10-24): 「普段からマイクをオンにしていていいので
私の声をまず学習してほしい」。

**相手の声は録らない。** 録るのはマイク入力だけで、通話の受話音声は
入らない(スピーカーから回り込む分だけは入るので、イヤホンが確実)。

守ること
--------
**落ちても貯めた分は残す。** 60 秒ごとにファイルへ落とす。
**形式は学習に合わせる。** 16kHz・単チャンネル・16bit。
**無音は捨てる。** 誰も喋っていない 60 秒は負例として役に立たない。

合図の受け方が 2 つある
----------------------
利用者の指定(2026-10-24): 「**私の指示でそれができるように**」。
ターミナルで Enter を押すのではなく、**会話の側から合図したい**。

だから合図を**ファイルでも受ける**。`--mark` に指定した名前の
ファイルが現れたら、直前の 2.5 秒を正例にしてファイルを消す。
**外の処理から常駐へ伝える道はファイルにしておくと、誰からでも押せる。**

使い方
------
    python scripts/listen_wake.py --mark logs/wake-mark

通話しながら放っておくと負例が溜まる。**「ねえヴェルビス」と言って
から合図**すると、直前の 2.5 秒が正例として切り出される。
終わるときは Ctrl+C。
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import queue
import sys
import threading
import time
import wave

import numpy as np

#: 学習が要求する取り込み速度。**変えない。**
RATE: int = 16000

#: 正例として切り出す長さ(秒)。`total_length: 32000` = 2 秒より少し長く
#: 取り、言い終わりが切れないようにする。学習側で左詰めに切られる。
GRAB_SECONDS: float = 2.5

#: 遡れる長さ(秒)。**合図は会話を経由して来るので遅れる。**
#: 2026-10-24、直前 2.5 秒しか持たない作りにして**1 本目を取り逃した**
#: (「声が入っていないので採りません」で弾かれた)。利用者が言う →
#: 文字を打つ → こちらが読む → 合図を置く、で数秒から十数秒かかる。
#: **合図の経路の遅れより長く持つ。** 15 秒あれば打つ時間を含めて足りる。
#: 持った中から**一番声が大きい 2.5 秒**を選ぶので、長く持っても
#: 切り出す中身は変わらない。
KEEP_SECONDS: float = 60.0

#: 1 回の合図で採る上限。**続けて何回か言ってまとめて合図**できる
#: ようにするため。会話を経由する合図は 1 回ごとに往復が要るので、
#: 1 回で何本取れるかが溜まる速さを決める。
MAX_GRABS: int = 8

#: 負例を 1 ファイルに入れる長さ(秒)。短いと数が増えすぎ、長いと
#: 落ちたときに失う分が増える。
CHUNK_SECONDS: float = 60.0

#: 無音とみなす振幅(16bit)。この下だけの区間は負例にしない。
VOICE_FLOOR: int = 400

#: 負例に採るのに要る「喋っている割合」。会話の無い 60 秒は捨てる。
#: **暫定値。** 実際に貯めてから、採用率を見て直す。
MIN_VOICED_RATIO: float = 0.05
# **落とすかどうかは「割合」ではなく「喋った秒数」で決める。**
# 割合で見ると、60 秒のうち 2 秒だけ喋った回が 3.3% になって捨てられる
# (2026-10-24、利用者の指定「しゃべってる音声をすべて録音して」で判明)。
# 通話では短い返事が多いので、割合では取りこぼす。
MIN_VOICE_SECONDS: float = 0.4


def print_now(*args, **kw) -> None:
    """**即座に出す print。** 背景で走らせると Python が出力を溜め込み、
    `cat` しても空に見える。2026-10-24 に実際にそうなり、生きているか
    死んでいるかを別の手段(プロセス一覧と合図ファイル)で確かめる羽目に
    なった。**見えない状態は、無いのと同じ。**
    """
    kw.setdefault("flush", True)
    print(*args, **kw)


def save(audio: np.ndarray, path: pathlib.Path) -> None:
    """16kHz・単チャンネル・16bit で書く。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(RATE)
        fh.writeframes(audio.astype("<i2").tobytes())


def loudest_window(audio: np.ndarray, width: int) -> np.ndarray:
    """持っている音の中から**一番声が大きい `width` 本**を返す。

    合図が遅れて届くので、遡った範囲のどこで言ったか分からない。
    **窓を滑らせて、一番エネルギーの高いところを選ぶ。**
    0.1 秒刻みで見る — それより細かくしても選ぶ中身は変わらない。
    """
    if audio.size <= width:
        return audio
    step = max(1, RATE // 10)
    best, best_score = 0, -1.0
    for start in range(0, audio.size - width + 1, step):
        chunk = audio[start:start + width]
        score = float(np.abs(chunk.astype("int32")).mean())
        if score > best_score:
            best, best_score = start, score
    return audio[best:best + width]
#: 1 回の発声として認める長さ(秒)。「ねえヴェルビス」の実測は 0.88〜1.51 秒。
#: これを超える塊は**複数回分か周りの会話**なので採らない。
MIN_UTTER: float = 0.35
MAX_UTTER: float = 1.9

#: 発声の区切りとみなす無音の長さ(秒)。これより短い切れ目は
#: 語中の間(「ねえ・ヴェルビス」の間)なので、同じ発声として繋ぐ。
# 無音がこれ以上続いたら「別の発声」とみなす。
# **実測から決めた値**(2026-10-24、溜めた 11 本の切れ目 32 件)。
#   語中の空き … 0.05 0.06 … 0.38 0.41 0.48  ←ここまで一続き
#   回と回の間 … 0.65 0.81 1.02 1.19 1.31 1.31 1.32
# 0.48 と 0.65 の間に空白があるので、その間を採る。
# 0.18 にしていたときは音節ごとに割れ、1 本が 0.00〜0.58 秒の断片
# 4〜6 個になっていた。**利用者の間合いではなくこの値が原因だった。**
GAP_SECONDS: float = 0.55
# 発声の前後に残す余白。子音の立ち上がりを切り落とさないため。
MARGIN_SECONDS: float = 0.15


def utterances(audio: np.ndarray, width: int, limit: int) -> list:
    """**無音で区切って、1 回ずつの発声を取り出す。**

    窓を滑らせて「一番大きい 2.5 秒」を採る形では、間合いが詰まると
    **1 本に複数回分が入る**(2026-10-24 の実測: 切り出した 11 本のうち
    8 本が声 2.1〜2.45 秒で、「ねえヴェルビス」単体の 0.88〜1.51 秒より
    明らかに長かった)。学習の枠は 2 秒なので、はみ出すと頭が落ちる。

    **利用者の間合いに頼らないで済むように、音の側で区切る。**
    無音が `GAP_SECONDS` 以上続いたら別の発声とみなし、長さが
    `MIN_UTTER`〜`MAX_UTTER` に収まるものだけを採る。
    会話はこの上限を超えるので自然に落ちる。

    返すのは**発声そのものに前後 `MARGIN_SECONDS` だけ足した長さ**で、
    本数は揃わない。`width` は上限としてだけ使う。

    **中心を `width` に揃える形にして一度失敗している**(2026-10-24)。
    揃える幅(2.5 秒)が発声の間隔より広いので、**隣の発声が同じ窓に
    入り直してしまう**。溜めた 11 本を切り直したら 15 本すべてが
    幅 2.14〜2.48 秒のままで、採用できたのは元から 1 回しか入っていない
    1 本だけだった。学習側(`augment_clips`)が 2 秒へ左詰めで揃えるので、
    **こちらで揃える必要はない。**
    """
    out: list = []
    if audio.size == 0:
        return out
    loud = np.abs(audio) > VOICE_FLOOR
    gap = int(RATE * GAP_SECONDS)
    # 無音の切れ目で区切る。`np.diff` で立ち上がりと立ち下がりを拾う。
    edges = np.diff(loud.astype("int8"))
    starts = (np.flatnonzero(edges == 1) + 1).tolist()
    ends = (np.flatnonzero(edges == -1) + 1).tolist()
    if loud[0]:
        starts.insert(0, 0)
    if loud[-1]:
        ends.append(audio.size)
    # 短い切れ目で繋ぐ(語中の間を割らない)
    runs: list = []
    for s, e in zip(starts, ends):
        if runs and s - runs[-1][1] < gap:
            runs[-1] = (runs[-1][0], e)
        else:
            runs.append((s, e))
    # 長さで選び、声の大きい順に採る
    scored = []
    for s, e in runs:
        length = (e - s) / RATE
        if not (MIN_UTTER <= length <= MAX_UTTER):
            continue
        score = float(np.abs(audio[s:e].astype("int32")).mean())
        scored.append((score, s, e))
    scored.sort(reverse=True)
    margin = int(RATE * MARGIN_SECONDS)
    for _, s, e in scored[:limit]:
        start = max(0, s - margin)
        stop = min(audio.size, e + margin, start + width)
        out.append(audio[start:stop])
    return out
def loud_windows(audio: np.ndarray, width: int, limit: int,
                 floor_ratio: float = 0.35) -> list:
    """**重ならない窓を、声の大きい順に最大 `limit` 本**返す。

    1 回の合図で複数本取れるようにするため。利用者が「ねえヴェルビス」を
    続けて何度か言って、**まとめて 1 回だけ合図**すれば全部拾える。
    会話を経由する合図は 1 回につき往復が要るので、**1 回で何本取れるかが
    溜まる速さを決める**(2026-10-24、1 本目を取り逃してから分かった)。

    `floor_ratio` は「一番大きい窓の何割まで採るか」。これより静かな窓は
    言っていない区間なので採らない。**無音を正例に混ぜると学習が壊れる。**
    """
    out: list = []
    if audio.size < width:
        return out
    step = max(1, RATE // 10)
    scored = []
    for start in range(0, audio.size - width + 1, step):
        chunk = audio[start:start + width]
        scored.append((float(np.abs(chunk.astype("int32")).mean()), start))
    scored.sort(reverse=True)
    if not scored:
        return out
    best = scored[0][0]
    taken: list = []
    for score, start in scored:
        if len(taken) >= limit:
            break
        if score < best * floor_ratio:
            break
        # **重なりを許さない。** 同じ発声を 2 本に数えない。
        if any(abs(start - t) < width for t in taken):
            continue
        taken.append(start)
        out.append(audio[start:start + width])
    return out
def voiced_ratio(audio: np.ndarray) -> float:
    """喋っている割合。**無音のファイルを貯めないため。**"""
    if audio.size == 0:
        return 0.0
    return float((np.abs(audio) > VOICE_FLOOR).mean())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pos", default="data/wake/real",
                        help="正例の置き場")
    parser.add_argument("--neg", default="data/wake/real_neg",
                        help="負例の置き場")
    parser.add_argument("--device", type=int, default=None,
                        help="入力機器の番号")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="この秒数で自動終了(試験用。0 で無制限)")
    parser.add_argument("--no-input", action="store_true",
                        help="Enter を待たない(外から合図するとき)")
    parser.add_argument("--mark", default="logs/wake-mark",
                        help="このファイルが現れたら正例を切り出して消す。**会話の側から合図するための口。**")
    args = parser.parse_args(argv)

    import sounddevice as sd

    pos, neg = pathlib.Path(args.pos), pathlib.Path(args.neg)
    grab = int(RATE * GRAB_SECONDS)
    keep = int(RATE * KEEP_SECONDS)
    chunk = int(RATE * CHUNK_SECONDS)
    mark = pathlib.Path(args.mark)
    # **始める前に残っている合図を消す。** 前回の分で切り出さない。
    if mark.exists():
        mark.unlink(missing_ok=True)
        print_now("（前回の合図が残っていたので消しました）")

    # **直前の音を持っておく。** 言ったあとに Enter を押すので、
    # 押された時点から遡って切り出す必要がある。
    recent: collections.deque = collections.deque(maxlen=keep)
    buffer: list[np.ndarray] = []
    buffered = 0
    marks: queue.Queue = queue.Queue()
    stop = threading.Event()
    counts = {"pos": 0, "neg": 0, "skipped": 0}

    def on_audio(indata, frames, time_info, status):
        if status:
            # 取りこぼしは**黙らせない。** 素材が欠けた証拠になる。
            print_now(f"  ** 取りこぼし: {status}", file=sys.stderr)
        mono = indata.reshape(-1).copy()
        recent.extend(mono.tolist())
        buffer.append(mono)

    def wait_for_marks():
        while not stop.is_set():
            try:
                input()
            except (EOFError, KeyboardInterrupt):
                return
            marks.put(time.time())

    print_now(f"正例: {pos}（既に {len(list(pos.glob('*.wav'))) if pos.exists() else 0} 本）")
    print_now(f"負例: {neg}（既に {len(list(neg.glob('*.wav'))) if neg.exists() else 0} 本）")
    print_now(f"{RATE}Hz・単チャンネル・{CHUNK_SECONDS:.0f} 秒ごとに落とす")
    print_now("**通話しながら放っておくと負例が溜まります。**")
    print_now("**合図は Enter か、合図のファイルを置くこと。**"
          f" {GRAB_SECONDS} 秒を正例にします。終わるのは Ctrl+C\n")

    if not args.no_input:
        threading.Thread(target=wait_for_marks, daemon=True).start()

    started = time.time()
    try:
        with sd.InputStream(samplerate=RATE, channels=1, dtype="int16",
                            device=args.device, blocksize=1600,
                            callback=on_audio):
            while True:
                time.sleep(0.2)
                # **ファイルの合図も見る。** 外から置かれたら切り出す。
                if mark.exists():
                    try:
                        mark.unlink()
                    except OSError as exc:
                        # 消せないと毎周切り出す。**黙らない。**
                        print_now("  **合図を消せなかった** "
                              + type(exc).__name__
                              + "。同じ合図で何度も切り出す恐れ",
                              file=sys.stderr)
                    else:
                        marks.put(time.time())
                # 正例の切り出し
                while not marks.empty():
                    marks.get()
                    held = np.array(recent, dtype="int16")
                    # **無音で区切って 1 回ずつ取り出す。**
                    # 窓を滑らせる形では複数回分が 1 本に入った。
                    clips = utterances(held, grab, MAX_GRABS)
                    kept_now = 0
                    for clip in clips:
                        if voiced_ratio(clip) < MIN_VOICED_RATIO:
                            continue
                        stamp = time.strftime("%Y%m%d_%H%M%S")
                        path = (pos / f"verbis_live_{stamp}_{counts['pos'] + 1:03d}.wav")
                        save(clip, path)
                        counts["pos"] += 1
                        kept_now += 1
                    if kept_now:
                        print_now(f"  正例 {kept_now} 本を切り出した（計 {counts['pos']} 本）")
                    else:
                        print_now("  **声が入っていないので採りません。**"
                                  " 言ってから合図してください")
                # 負例の落とし込み
                buffered = sum(len(b) for b in buffer)
                if buffered >= chunk:
                    whole = np.concatenate(buffer)
                    buffer.clear()
                    ratio = voiced_ratio(whole)
                    voice_s = ratio * whole.size / RATE
                    if voice_s < MIN_VOICE_SECONDS:
                        counts["skipped"] += 1
                        # **捨てたことも出す。** 黙って捨てると
                        # 「動いていない」と区別できない(2026-10-24 に
                        # 実際に区別できず、プロセス一覧で確かめた)。
                        print_now(f"  {CHUNK_SECONDS:.0f} 秒ぶんを捨てた"
                                  f"（喋ったのは {voice_s:.1f} 秒 < "
                                  f"{MIN_VOICE_SECONDS} 秒）"
                                  f" 捨てた計 {counts['skipped']} 本")
                    else:
                        stamp = time.strftime("%Y%m%d_%H%M%S")
                        save(whole, neg / f"room_{stamp}.wav")
                        counts["neg"] += 1
                        print_now(f"  負例 {counts['neg']} 本目"
                              f"（喋ったのは {voice_s:.1f} 秒）")
                if args.seconds and time.time() - started >= args.seconds:
                    break
    except KeyboardInterrupt:
        print_now("\n止めます。")
    finally:
        stop.set()
        # **残りを捨てない。** 60 秒に届かない分も声があれば残す。
        if buffer:
            whole = np.concatenate(buffer)
            tail_s = voiced_ratio(whole) * whole.size / RATE
            if tail_s >= MIN_VOICE_SECONDS and whole.size > RATE:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                save(whole, neg / f"room_{stamp}_tail.wav")
                counts["neg"] += 1

    print_now(f"\n正例 {counts['pos']} 本 / 負例 {counts['neg']} 本"
          f" / 無音で捨てた {counts['skipped']} 本")
    if counts["pos"] == 0:
        print_now("**正例が 0 本です。** 偽陽性は下げられますが、"
              "**呼んで反応するようにはなりません**（Recall は正例が要る）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
