"""ウェイクワードの敵対的負例を VOICEVOX で作る。

なぜ「似た音」が要るのか
------------------------
**反応してほしくない音のうち、難しいのは似ている音だけ。** 無関係な雑音は
簡単に外れるが、「ベルビス」「サービス」「エルビス」は音が近いので、
学習に入れないと誤検出する。openWakeWord の学習はこれを
`adversarial_negative` として扱い、正例と同じ重みで効く。

選んだ語の根拠
--------------
3 系統に分けた。

1. **1 音だけ違う** — ベルビス / デルビス / ヴェルビ / ヴェルニス。
   いちばん効く負例。ここで分離できないと実用にならない
2. **部分が一致する** — サービス / エルビス / ヴェール / ビス。
   `hey_jarvis` の実測(docs/a1-voice-input.md)で「サービスの話をしよう」が
   負例として挙がっていたので、同じ系統を入れる
3. **普通の発話** — こんにちは / ありがとう / 今日の天気。
   日常の会話で誤検出しないことを押さえる

変化の振り方を正例と変える
--------------------------
正例はスタイル × 速さ 3 × 高さ 3 = 1143 件にしたが、負例は**語数が多い**ので
スタイルだけ振る。語 24 × スタイル 127 = 3048 件で、正例と同じ桁に収まる。
増やすなら速さを足せばよい。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from scripts.make_wake_positives import TARGET_RATE, styles, synth, to_16k  # noqa: E402

#: 1 音だけ違う語。**造語なので控えめにする。**
#:
#: 当初は 9 語 × 全スタイル × 速さ × 高さ = 10287 件まで増やしたが、
#: 実測(2026-10-21)で**再現率が壊れた**(69.4% -> 2.9%)。
#: これらは日本語の語ではなく誰も言わないので、**存在しない脅威に
#: 再現率を払っていた。** 判断に使うのは `OVERLAP` と `PLAIN`、
#: それに公式の一般音声 2000 時間の側である。
#: ここは「1 音の差を見分ける感度がゼロではない」ことを押さえるために
#: 残すだけにして、**語数を 9 -> 4 に、韻律の振りも落とす。**
#:
#: 文言を「ねえヴェルビス」に変えたので、造語も頭を揃える
#: (「ヴェルビス」単独は**どちらにも入れない** — 鳴っても鳴らなくても
#:  実害が無く、学習の目標にすると「ねえ」を必須にする圧力になる)。
NEAR: tuple[str, ...] = (
    "ねえベルビス", "ねえデルビス", "ねえヴェルビ", "ねえヴェルピス",
)

#: 部分が一致する語。`hey_jarvis` の実測で挙がっていた系統。
OVERLAP: tuple[str, ...] = (
    "サービス", "エルビス", "ヴェール", "ビス", "ヴェルヴェット",
    "ベルベット", "ヴェルディ", "サービスの話をしよう",
)

#: 普通の発話。日常で誤検出しないことを押さえる。
PLAIN: tuple[str, ...] = (
    "こんにちは", "ありがとう", "おはよう", "今日の天気",
    "タイマーを三分", "はい、そうですね", "いってきます",
    # **「ねえ」で始まる普通の発話を足した**(2026-10-21)。
    # 文言を「ねえヴェルビス」にしたので、「ねえ」だけで鳴っては困る。
    # ここは実在の言い方なので、**判断に使う側**の負例である。
    "ねえ、ちょっといい", "ねえ、聞いてる", "ねえ、お茶飲む",
    "ねえねえ", "ねえ、何時だっけ",
)

#: **実在する発話のうち、音が近いもの。**(2026-10-30 に足した)
#:
#: なぜ別の束にするか
#: ------------------
#: `PLAIN` は 12 件で、「こんにちは」「ありがとう」のように**音が遠い**。
#: 音が遠い負例はいくらでも作れるが、**外れるので学習に効かない。**
#: 実際に誤起動するのは「ベル」「ビス」「ヴェ」「エル」を含む**実在の
#: 言い方**である。`OVERLAP` がその系統だが 8 件しかなく、しかも単語だけで
#: 文になっていない。
#:
#: **ラベルは作った時点で確定している。** どれもウェイクワードではない。
#: 鳴らなかった周の正解が無い本番の判定と違い、ここは見逃し率が出せる。
#: これが「向こうの PC と無関係に測れる」唯一の型。
#:
#: **学習にすぐ混ぜない。** この repo は造語を 1143 -> 10287 件に増やして
#: 再現率を 69.4% -> 2.9% に壊した記録を持つ。`auto_train` は偽陽性の目標を
#: 外すと負例の重みを 2 倍にして正例を潰すので、**足す前に今のモデルで
#: 測る。** 生成先を別にしてあるのはそのため(`--only domain`)。
NEAR_SOUND: tuple[str, ...] = (
    # ベル
    "ベルトを締めてください", "玄関のベルが鳴った", "ベルが鳴る前に出る",
    "ランドセルを置いて", "テーブルの上に置いた", "ラベルを貼り替える",
    "カラベルって船の名前", "モデルルームを見てきた",
    "ホテルのベルボーイ", "パステルカラーがいい",
    # ビス
    "ビスケットを食べよう", "ビスを締め直す", "ネジとビスを買ってくる",
    "サービスエリアで休む", "サービス終了のお知らせ",
    "サブスクのサービスを解約した", "ビストロで食べた",
    "アドバイスをもらった", "デバイスが見つからない",
    # ヴェ / ベ
    "ヴァイオリンを習ってる", "ベランダに出しておいて",
    "ベースの音が大きい", "ベテランの人に聞いた",
    "ヴィンテージの服を買った", "インターフェースが変わった",
    # エル
    "エレベーターで五階まで", "エレガントな服装",
    "モデルチェンジしたらしい", "ラベルの文字が小さい",
    "シリアル番号を教えて", "ケーブルが抜けてる",
    "テーブルを拭いておいて", "サンプルを送ってもらった",
    # サーバー・サービス系(想定する利用場面で出る語)
    "サーバーが落ちてる", "サーバーを再起動して",
    "ゲームのサーバーに人がいる", "サーバーのログを見た",
    "そのサービスはもう使ってない",
    # 「ねえ」+ 音の近い語。**いちばん危ない形。**
    "ねえベルト取って", "ねえサービスどうなった", "ねえサーバー見て",
    "ねえテーブル拭いた", "ねえビスケットある",
    "ねえベランダの洗濯物", "ねえエレベーター来た",
    "ねえベースの音下げて", "ねえラベル貼った",
)

#: **想定する利用場面の領域の発話。**(2026-10-30 に足した)
#: 音は遠いが、**実際に話す言葉で鳴っては困る**ので押さえる。
#: 領域は実際に使う場面から採ったものだけにした
#: (ゲームのサーバー / ゲームの進行 / IoT 機器 / 天気 / タイマー / 通話の相槌)。
#: 想像で書いた発話は入れない — この repo は「機械生成の学習データは
#: 6 回とも手書きを超えられなかった。原因は発話を想像して作っていたこと」
#: と記録している。
DOMAIN: tuple[str, ...] = (
    # ゲームのサーバー
    "ゲームのサーバー再起動していい", "人がいるか確認して",
    "まだログインしてる人がいる", "恐竜がいなくなってる",
    # ゲームの進行
    "配合してもいいと思う", "スカウトに失敗した", "全滅したから戻る",
    "セーブしてから進めて", "雪山のマップが分からない",
    "チャートの順番を確認する", "闘技場に行くのは後", "所持金が足りない",
    # IoT 機器
    "ラズパイに繋がらない", "センサーの値が変だ", "ラインに通知が来た",
    # 天気・時間・家事
    "今日は雨が降りそう", "明日の天気はどうかな", "洗濯物を取り込んで",
    "ゴミを出しておいて", "そろそろ出かける時間",
    "三十分たったら教えて", "お風呂を沸かしておいて",
    # 通話の相槌(録音にいちばん多く出る形)
    "うんうん、そうだね", "なるほどね", "それでどうなったの",
    "ちょっと待って", "いやそうじゃなくて", "あーわかるわかる",
    "まじで", "そうなんだ", "えー、ほんとに", "はいはい",
)

PHRASES: tuple[str, ...] = NEAR + OVERLAP + PLAIN

#: **1音違いの語だけ、正例と同じだけ韻律を振る。**
#: 実測(2026-10-21): 正例を 8001 件(速さ3 × 高さ3 × 抑揚3 × アクセント3)に
#: 増やし、負例は 3048 件(速さ・高さ・抑揚・アクセントを一切振らない)の
#: まま学習したところ、**1音違いが 108 件中 56 件通った**(閾値 0.5、
#: スコア中央 0.650)。「ベルビス」「デルビス」を速く/遅く/高く/低く
#: 言った例を一度も見ていないので、差を無視する方向に general化する。
#: 部分一致と普通の発話は振らない — こちらは語そのものが違うので、
#: 韻律の多様性より語数のほうが効く。
#: **振りを落とした。** 上の注記のとおり、造語を厚くすると再現率が壊れる。
NEAR_SPEEDS: tuple[float, ...] = (0.9, 1.1)
NEAR_PITCHES: tuple[float, ...] = (0.0,)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/wake/negatives",
                        help="wav を並べる先")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0,
                        help="この件数で打ち切る(0 で全部)")
    # **学習用と測定用を混ぜない。** 2026-10-30 に足した束(`NEAR_SOUND` /
    # `DOMAIN`)は、まず今のモデルを測るために作る。学習に混ぜると
    # `auto_train` が負例の重みを 2 倍にして正例を潰す恐れがあるので、
    # **足す前に測る。** 既定は従来どおり学習用の 3 束だけ。
    # **測定にスタイルの多様性は要らない。** 偽陽性を見るのに必要なのは
    # 語数のほうで、同じ文を 127 通りの声で読んでも新しい情報は薄い。
    # 実測 2026-10-30: 79 語 × 127 スタイル = 10,033 件で合成に約 4 時間。
    # 8 スタイルなら 632 件・約 16 分で、語は全部通る。
    parser.add_argument("--styles", type=int, default=0,
                        help="使うスタイル数の上限(0 で全部)。"
                             "測定では語数が効くので絞ってよい")
    parser.add_argument("--only", choices=("train", "measure", "all"),
                        default="train",
                        help="train=従来の3束(既定) / "
                             "measure=音の近い実在発話と領域発話だけ / all=全部")
    args = parser.parse_args(argv)
    chosen = {"train": PHRASES,
              "measure": NEAR_SOUND + DOMAIN,
              "all": PHRASES + NEAR_SOUND + DOMAIN}[args.only]

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    try:
        ids = styles()
    except Exception as exc:              # noqa: BLE001
        print(f"VOICEVOX に繋がりません ({type(exc).__name__})",
              file=sys.stderr)
        return 1

    if args.styles and args.styles < len(ids):
        # **端から取る。** 無作為に選ぶと走らせ直すたびに集合が変わり、
        # 前回との比較ができなくなる。
        ids = ids[:args.styles]
    jobs = []
    for phrase in chosen:
        if phrase in NEAR:
            # **1音違いだけ韻律を振る。** 理由は NEAR_SPEEDS の注記。
            for style in ids:
                for speed in NEAR_SPEEDS:
                    for pitch in NEAR_PITCHES:
                        jobs.append((phrase, style, speed, pitch))
        else:
            for style in ids:
                jobs.append((phrase, style, args.speed, 0.0))
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"{len(jobs)} 件を作ります")
    print(f"  1音違い {len(NEAR)} 語 × スタイル {len(ids)}"
          f" × 速さ {len(NEAR_SPEEDS)} × 高さ {len(NEAR_PITCHES)}"
          f" = {len(NEAR) * len(ids) * len(NEAR_SPEEDS) * len(NEAR_PITCHES)}")
    print(f"  部分一致 {len(OVERLAP)} 語 / 普通 {len(PLAIN)} 語"
          f"（こちらは振らない）")
    print(f"  --only {args.only}: 語数 {len(chosen)}"
          + ("（音の近い実在発話 " + str(len(NEAR_SOUND))
             + " + 領域発話 " + str(len(DOMAIN)) + "）"
             if args.only != "train" else ""))

    made = failed = 0
    for text, style, speed, pitch in jobs:
        stem = f"{text}_s{style}"
        if text in NEAR:
            stem += f"_v{speed}_p{pitch}".replace(".", "-")
        path = out / f"{stem}.wav"
        if path.exists():
            made += 1
            continue
        try:
            frames, channels = to_16k(synth(text, style, speed, pitch))
        except Exception as exc:          # noqa: BLE001
            failed += 1
            if failed <= 3:
                print(f"  失敗 {text} style={style}: {type(exc).__name__}",
                      file=sys.stderr)
            continue
        import wave
        with wave.open(str(path), "wb") as dst:
            dst.setnchannels(channels)
            dst.setsampwidth(2)
            dst.setframerate(TARGET_RATE)
            dst.writeframes(frames)
        made += 1
        if made % 400 == 0:
            print(f"  {made}/{len(jobs)}")

    print(f"作成 {made} 件 / 失敗 {failed} 件 -> {out}")
    return 0 if made else 1


if __name__ == "__main__":
    raise SystemExit(main())
