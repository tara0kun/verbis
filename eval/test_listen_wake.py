"""録音の道具の試験。**マイクが要らない部分を全部縛る。**

この道具にはマイクが要るので、全部を自動で試せない。だから
**マイクが要らない所(窓の選び方・無音の判定・書き出しの形式)は
必ず試験で押さえる。** 試せない所(実際の取り込み)は実測で確かめ、
確かめた事実をここに書き残す。

2026-10-24 の実測で確かめたこと:
- 合図のファイルを置くと 3 秒以内に消える(= 読んでいる)
- 無音のときは正例として採らない(「声が入っていない」で弾いた)
- 背景で走らせると出力が溜まって状態が見えない → 即時出力に直した
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import wave

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

_SPEC = importlib.util.spec_from_file_location(
    "listen_wake", pathlib.Path(__file__).resolve().parent.parent
    / "scripts" / "listen_wake.py")
lw = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lw)


def silence(seconds: float, level: int = 30) -> np.ndarray:
    """ほぼ無音。**完全な 0 にしない** — 実際のマイクは常に少し拾う。"""
    return (np.random.randn(int(lw.RATE * seconds)) * level).astype("int16")


def speech(seconds: float, level: int = 6000) -> np.ndarray:
    """声くらいの大きさの音。"""
    return (np.random.randn(int(lw.RATE * seconds)) * level).astype("int16")


# === 窓の選び方 ==========================================================

def test_the_loudest_window_is_found_in_a_long_buffer():
    """**遡った中から声のある所を選ぶこと。**

    合図は会話を経由して遅れて届くので、どこで言ったか分からない。
    2026-10-24、直前 2.5 秒しか持たない作りで**1 本目を取り逃した**。
    """
    audio = np.concatenate([silence(7), speech(1), silence(7)])
    width = int(lw.RATE * lw.GRAB_SECONDS)
    got = lw.loudest_window(audio, width)
    assert len(got) == width, len(got)
    assert np.abs(got).max() > 3000, "声の部分を拾えていない"
    assert np.abs(got.astype("int32")).mean() > \
        np.abs(audio.astype("int32")).mean() * 2


def test_a_short_buffer_is_returned_whole():
    """**窓より短い音はそのまま返すこと。** 切り落とさない。"""
    audio = speech(1.0)
    got = lw.loudest_window(audio, int(lw.RATE * lw.GRAB_SECONDS))
    assert len(got) == len(audio)


# === 1 回の合図で複数本 ==================================================

def test_several_utterances_are_cut_from_one_signal():
    """**続けて言った分を 1 回の合図で全部拾うこと。**

    合図は 1 回ごとに会話の往復が要るので、**1 回で何本取れるかが
    溜まる速さを決める**。3 回言ったら 3 本採れること。
    """
    gap = silence(3)
    audio = np.concatenate([gap, speech(1), gap, speech(1), gap, speech(1), gap])
    got = lw.loud_windows(audio, int(lw.RATE * lw.GRAB_SECONDS), lw.MAX_GRABS)
    assert len(got) == 3, f"{len(got)} 本しか採れていない"
    for clip in got:
        assert np.abs(clip).max() > 3000, "静かな窓が混ざっている"


def test_the_windows_do_not_overlap():
    """**同じ発声を 2 本に数えないこと。**"""
    audio = np.concatenate([silence(3), speech(1), silence(3)])
    width = int(lw.RATE * lw.GRAB_SECONDS)
    got = lw.loud_windows(audio, width, lw.MAX_GRABS)
    assert len(got) == 1, f"1 回の発声が {len(got)} 本になっている"


def test_quiet_windows_are_not_taken():
    """**一番大きい窓より十分静かな所は採らないこと。**

    無音を正例に混ぜると学習が壊れる。
    """
    audio = np.concatenate([silence(3), speech(1, level=6000),
                            silence(3), speech(1, level=200), silence(3)])
    got = lw.loud_windows(audio, int(lw.RATE * lw.GRAB_SECONDS), lw.MAX_GRABS)
    assert len(got) == 1, f"静かな発声も採っている（{len(got)} 本）"


def test_the_limit_is_respected():
    """**上限を超えて採らないこと。**"""
    parts = []
    for _ in range(12):
        parts += [silence(3), speech(1)]
    audio = np.concatenate(parts)
    got = lw.loud_windows(audio, int(lw.RATE * lw.GRAB_SECONDS), 4)
    assert len(got) == 4, len(got)


def test_nothing_is_taken_from_a_buffer_shorter_than_the_window():
    """**窓に足りない音からは採らないこと。**"""
    assert lw.loud_windows(speech(1.0), int(lw.RATE * 2.5), 8) == []


# === 無音の判定 ==========================================================

def test_silence_is_not_counted_as_voice():
    """**無音を声と数えないこと。** 無音の負例は役に立たない。"""
    assert lw.voiced_ratio(silence(5)) < lw.MIN_VOICED_RATIO


def test_speech_is_counted_as_voice():
    """**声は声と数えること。**"""
    assert lw.voiced_ratio(speech(5)) >= lw.MIN_VOICED_RATIO


def test_an_empty_buffer_is_not_voice():
    """**空の音で割り算しないこと。** 0 除算で落ちない。"""
    assert lw.voiced_ratio(np.array([], dtype="int16")) == 0.0


# === 書き出しの形式 ======================================================

def test_the_file_matches_what_training_requires(tmp_path):
    """**16kHz・単チャンネル・16bit で書くこと。**

    openWakeWord の特徴量抽出が 16kHz 前提で、違う速度だと無言で狂う。
    """
    path = tmp_path / "x.wav"
    lw.save(speech(2.0), path)
    with wave.open(str(path)) as fh:
        assert fh.getframerate() == 16000, fh.getframerate()
        assert fh.getnchannels() == 1, fh.getnchannels()
        assert fh.getsampwidth() == 2, fh.getsampwidth()
        assert abs(fh.getnframes() / 16000 - 2.0) < 0.01


def test_the_clip_fits_the_training_window():
    """**切り出しは学習の枠(2 秒)を大きく超えないこと。**

    `total_length: 32000` = 2 秒で、超えると学習時に左詰めで切られる。
    言い終わりが切れないよう少し長く取るが、長すぎると頭が落ちる。
    """
    assert 2.0 <= lw.GRAB_SECONDS <= 3.0, lw.GRAB_SECONDS


def test_the_buffer_is_long_enough_for_a_relayed_signal():
    """**合図の経路の遅れより長く持つこと。**

    合図は会話を経由するので、言う → 打つ → 読む → 置く で十数秒かかる。
    2026-10-24 に 2.5 秒しか持たず取り逃した。
    """
    assert lw.KEEP_SECONDS >= 15.0, lw.KEEP_SECONDS


# === 無音で区切って 1 回ずつ取り出すこと（2026-10-24 の実測）===========
#   窓を滑らせて「一番大きい 2.5 秒」を採る形では、間合いが詰まると
#   **1 本に複数回分が入った。** 実測: 切り出した 11 本のうち 8 本が
#   声 2.1〜2.45 秒で、「ねえヴェルビス」単体の 0.88〜1.51 秒より明らかに
#   長い。学習の枠は 2 秒なので、はみ出すと頭が落ちる。
#   **利用者の間合いに頼らず、音の側で区切る。**

def utter(seconds: float = 1.0) -> np.ndarray:
    """「ねえヴェルビス」くらいの長さの声。"""
    return speech(seconds)


def test_close_together_utterances_are_separated():
    """**普段の間合いで 1 回ずつに分かれること。**

    **当初は「0.3 秒でも分ける」ことを狙っていたが、実測がその前提を
    否定した**(2026-10-24)。利用者自身の語中の空きが 0.48 秒まであり、
    0.3 秒では語中と回の間を区別できない。一方で回と回の間は実測で
    0.65〜1.32 秒あったので、**利用者にお願いしなくても足りている。**
    ここでは実測の下限寄りの 0.7 秒で確かめる。
    """
    gap = silence(0.7)
    audio = np.concatenate([silence(1), utter(), gap, utter(), gap, utter(),
                            silence(1)])
    got = lw.utterances(audio, int(lw.RATE * lw.GRAB_SECONDS), lw.MAX_GRABS)
    assert len(got) == 3, f"{len(got)} 本に分かれた"


def test_continuous_speech_is_not_taken():
    """**会話のような長い発声は採らないこと。**

    上限を超える塊は「ねえヴェルビス」ではない。
    """
    audio = np.concatenate([silence(1), speech(5.0), silence(1)])
    got = lw.utterances(audio, int(lw.RATE * lw.GRAB_SECONDS), lw.MAX_GRABS)
    assert got == [], f"{len(got)} 本採ってしまった"


def test_a_pause_inside_the_phrase_does_not_split_it():
    """**語中の間で割らないこと。** 「ねえ・ヴェルビス」の間がある。"""
    # 実測の語中の空きは 0.48 秒まであった
    audio = np.concatenate([silence(1), utter(0.4), silence(0.45),
                            utter(0.5), silence(1)])
    got = lw.utterances(audio, int(lw.RATE * lw.GRAB_SECONDS), lw.MAX_GRABS)
    assert len(got) == 1, f"{len(got)} 本に割れた"


def test_a_clip_is_the_utterance_plus_a_margin():
    """**切り出しは発声の長さ＋余白で、窓の幅に揃えないこと。**

    揃えていたのが 2026-10-24 の不具合。揃える幅(2.5 秒)が発声の
    間隔より広いので、隣の発声が同じ窓に入り直していた。
    """
    audio = np.concatenate([silence(1), utter(0.9), silence(1)])
    width = int(lw.RATE * lw.GRAB_SECONDS)
    clip = lw.utterances(audio, width, 1)[0]
    want = (0.9 + 2 * lw.MARGIN_SECONDS) * lw.RATE
    assert abs(len(clip) - want) < 0.1 * lw.RATE, len(clip) / lw.RATE
    assert len(clip) < width, "窓の幅に揃っている"


def test_close_takes_do_not_land_in_one_clip():
    """**間合いを詰めて 3 回言っても、1 本に混ざらないこと。**

    実データの形を写した試験。2026-10-24 に溜めた 11 本は 2.5 秒の中に
    発声が 2〜4 個あり、切り直しても 15 本すべてが幅 2.14〜2.48 秒の
    ままだった(採用できたのは 1 本)。
    """
    # 空きは実測の「回と回の間」(0.65〜1.32 秒)に合わせる
    audio = np.concatenate([utter(0.9), silence(1.0), utter(0.9),
                            silence(1.0), utter(0.9)])
    width = int(lw.RATE * lw.GRAB_SECONDS)
    got = lw.utterances(audio, width, lw.MAX_GRABS)
    assert len(got) == 3, f"{len(got)} 本に割れた"
    cap = (lw.MAX_UTTER + 2 * lw.MARGIN_SECONDS) * lw.RATE
    for clip in got:
        assert len(clip) <= cap, len(clip) / lw.RATE
        loud = np.abs(clip) > lw.VOICE_FLOOR
        first = int(np.argmax(loud))
        last = len(loud) - int(np.argmax(loud[::-1]))
        span = (last - first) / lw.RATE
        assert span <= lw.MAX_UTTER, f"声の幅が {span:.2f} 秒"


def test_a_clip_is_not_mostly_speech():
    """**切り出した中の声が、1 回分の長さに収まること。**

    これが 2.5 秒いっぱいになっているのが 2026-10-24 の不具合だった。
    """
    audio = np.concatenate([silence(1), utter(1.0), silence(1)])
    width = int(lw.RATE * lw.GRAB_SECONDS)
    clip = lw.utterances(audio, width, 1)[0]
    loud = np.abs(clip) > lw.VOICE_FLOOR
    first = int(np.argmax(loud))
    last = len(loud) - int(np.argmax(loud[::-1]))
    voice = (last - first) / lw.RATE
    assert voice <= lw.MAX_UTTER, f"声が {voice:.2f} 秒ある"


def test_silence_yields_nothing():
    """**無音からは採らないこと。**"""
    assert lw.utterances(silence(10), int(lw.RATE * 2.5), 8) == []


def test_the_limit_is_respected_for_utterances():
    """**上限を超えて採らないこと。**"""
    parts = [silence(1)]
    for _ in range(10):
        parts += [utter(), silence(0.7)]
    got = lw.utterances(np.concatenate(parts), int(lw.RATE * 2.5), 3)
    assert len(got) == 3, len(got)


def test_a_short_reply_in_a_long_chunk_is_kept():
    """**60 秒のうち数秒しか喋っていない回も残すこと。**

    割合(5%)で見ていたとき、2 秒の返事は 3.3% になって捨てられていた。
    通話では短い返事が多く、利用者の指定は「しゃべってる音声をすべて」
    なので、**割合ではなく喋った秒数で決める**(2026-10-24)。
    """
    audio = np.concatenate([silence(29), utter(2.0), silence(29)])
    ratio = lw.voiced_ratio(audio)
    voice_s = ratio * audio.size / lw.RATE
    assert voice_s >= lw.MIN_VOICE_SECONDS, f"{voice_s:.2f} 秒で捨てられる"
    # 旧い歯止めなら落ちていたことも押さえる
    assert ratio < lw.MIN_VOICED_RATIO, f"割合 {ratio:.1%} では落ちない"


def test_dead_air_is_still_dropped():
    """**無音の 60 秒は残さないこと。** 容量を食うだけ。"""
    audio = silence(60)
    voice_s = lw.voiced_ratio(audio) * audio.size / lw.RATE
    assert voice_s < lw.MIN_VOICE_SECONDS, f"{voice_s:.2f} 秒"
