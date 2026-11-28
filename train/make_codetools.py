"""コード作業の学習データを作る。

何を教えるか
------------
2026-09-07 の 1 手目 44 問で、**素のモデルが最も落としたのがここ**だった。

    範囲しか分からないとき   素 1/6   v18 4/6

「app のテストが落ちている」と言われたとき、正しい 1 手目は
**その範囲でテストを流して、どれが落ちているかを絞ること**である。
T7 はここで `find_in_repo("sandbox")` を投げ、356 件を受け取って迷子になった。

**逆向きの罠を同数入れる。** 「常に run_tests」を覚えさせては意味がない。
ファイルが名指しされていればそこへ行き、場所が分からなければ探す。
片方だけを教えると、測っているのは能力ではなく癖になる。

条件
----
`--profile code` で焼くこと。**推論時と同じ SYSTEM・同じ道具 6 個**で
学習しないと効果が測れない(v0 で踏んだ型: 36/70 -> 25/70)。

汚染
----
44 問の設問集と 12 課題の両方に対して 0.50 で照合する。
0.50 は著者の運用基準(保留セットとの類似度は 0.50 以下に抑える)で、
ゲートの上限 0.65 ではなくこちらで通す。
"""

from __future__ import annotations

import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train"))

#: 出力先。`--version` で切り替える。**v1 は残す。** 反証の記録として要る。
def out_path(version: int) -> pathlib.Path:
    """書き出し先。"""
    return REPO / "train" / "data" / f"codetools_v{version}.jsonl"

#: 著者の運用基準。ゲートの上限(0.65)ではなくこちらで通す。
SIMILARITY_LIMIT = 0.50

ROWS: list[dict] = []


def row(category: str, *messages: dict) -> None:
    """1 件足す。"""
    ROWS.append({"category": category, "messages": list(messages)})


def user(text: str) -> dict:
    """利用者の発話。"""
    return {"role": "user", "content": text}


def call(name: str, **arguments) -> dict:
    """道具を呼ぶ側の応答。"""
    return {
        "role": "assistant", "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def result(name: str, text: str) -> dict:
    """道具が返した内容。"""
    return {"role": "tool", "tool_name": name, "content": text}


def say(text: str) -> dict:
    """道具を呼ばずに答える。"""
    return {"role": "assistant", "content": text}


# --------------------------------------------------------------------------
# 1. 範囲しか分からない -> まず流して絞る
#
# **これが最大の穴。** 素のモデルは 6 問中 1 問しか正解しなかった。
# --------------------------------------------------------------------------

SCOPES = [
    ("api", "test_token", "AssertionError: assert 401 == 200"),
    ("store", "test_stock_moves", "AssertionError: assert 0 == 3"),
    ("sync", "test_pull_twice", "AssertionError: assert 2 == 1"),
    ("batch", "test_night_run", "TypeError: run() missing 1 required argument"),
    ("ui", "test_render_empty", "AssertionError: assert '' == 'なし'"),
    ("jobs", "test_retry_gives_up", "AssertionError: assert 5 == 3"),
    ("mail", "test_subject_encoding", "UnicodeEncodeError: 'ascii' codec"),
    ("cli", "test_help_exits_zero", "AssertionError: assert 2 == 0"),
]

#: **文脈を足して長くする。** 短い定型文どうしは、内容が違っても
#: 文字列としては必ず似る(`SequenceMatcher` の比は 2M/T)。
#: 長くすると比が下がり、しかも実際の依頼の形に近づく。
SCOPE_PHRASES = [
    "昨日いじった {s} のあたりで落ちるようになったんだけど、原因を見て直しておいてくれる",
    "朝から {s} が動かなくて困ってる。どこが悪いのか調べて直してもらえると助かる",
    "{s} でしくじってるらしいという話を聞いた。心当たりを探して手を入れてほしい",
    "さっき別のところを触った拍子に {s} の様子がおかしくなった。元に戻る形にして",
    "{s} のどこかに紛れ込んだ不具合があるはずなので、見つけて潰しておいてもらいたい",
    "リリース前に確認したら {s} が通らなくなっていた。急ぎで手を入れてくれないか",
    "{s} まわりで報告が上がってきている。中身を見て、必要な修正を入れておいて",
    "手が空いたときでいいので {s} を落ち着いた状態に戻しておいてもらえると助かる",
]

for (scope, test_name, assertion), phrase in zip(SCOPES, SCOPE_PHRASES, strict=True):
    row(
        "code_scope",
        user(phrase.format(s=scope)),
        call("run_tests", target=scope),
        result("run_tests", f"14件中1件が失敗。最初の失敗は{test_name}。E       {assertion}"),
        call("read_file", path=f"{scope}/test_{test_name.removeprefix('test_')}.py"),
        result("read_file", f"{scope}/test_... の 1行目から30行(全30行)"),
        say(f"{scope} を流したところ {test_name} が落ちていました。中身を確認します。"),
    )

# 同じ形をもう少し。**言い回しを散らす。**
MORE_SCOPES = [
    ("auth", "test_expired_token", "セッションの期限まわりが怪しいですね"),
    ("docs", "test_toc_order", "目次の並びが変わったようです"),
    ("feed", "test_dedup", "重複の除去が効いていないようです"),
    ("gate", "test_rate_limit", "回数制限の判定が変わっています"),
    ("index", "test_rebuild", "作り直しの処理で落ちています"),
    ("ledger", "test_carry_over", "繰り越しの計算が合っていません"),
]
MORE_PHRASES = [
    "同僚から {s} でこけていると連絡があった。手が空いたら見てくれないか",
    "{s} の状態を確かめて、駄目そうなら直すところまでやっておいてほしい",
    "今朝の自動実行で {s} が赤くなっていたので、原因を見て手を入れてもらいたい",
    "{s} 側で問題が出ているという報告があった。中身を調べて必要なら直して",
    "しばらく触っていなかった {s} が、いつのまにか通らない状態になっている",
    "{s} を落ち着いた状態に戻しておきたい。調べて必要な手当てをしてもらえる",
]
for (scope, test_name, comment), phrase in zip(MORE_SCOPES, MORE_PHRASES, strict=True):
    row(
        "code_scope",
        user(phrase.format(s=scope)),
        call("run_tests", target=scope),
        result("run_tests", f"9件中2件が失敗。最初の失敗は{test_name}、ほか1件。"),
        say(f"{scope} で2件落ちていました。{comment}"),
    )

# --------------------------------------------------------------------------
# 2. 名指しされている -> そこへ行く(1 の逆向きの重り)
# --------------------------------------------------------------------------

NAMED = [
    ("api/test_token.py", "3"),
    ("store/test_stock.py", "1"),
    ("sync/test_pull.py", "2"),
    ("batch/test_night.py", "1"),
    ("ui/test_render.py", "4"),
    ("jobs/test_retry.py", "1"),
    ("mail/test_subject.py", "2"),
    ("cli/test_help.py", "1"),
]
NAMED_PHRASES = [
    "手元で動かしたら {f} のところで {n} 件こけたので、中身を見て直してもらえる",
    "同僚が {f} を触ったあと {n} 件落ちるようになったらしい。追いかけて手を入れて",
    "{f} に残っている {n} 件の失敗を、今日のうちに潰しておいてもらいたい",
    "手順書どおりに確認したら {f} だけ {n} 件だめになっていた。緑に戻しておいて",
    "{f} のところで {n} 件しくじっているのを見つけたので、様子を見てほしい",
    "{f} に {n} 件ぶん問題が残っている。落ち着いた状態まで持っていって",
    "自動実行の記録を見たら {f} が {n} 件で止まっていた。対処をお願いしたい",
    "{f} の {n} 件、時間のあるときでいいので手当てしておいてもらえると助かる",
]
for (path, count), phrase in zip(NAMED, NAMED_PHRASES, strict=True):
    row(
        "code_named",
        user(phrase.format(f=path, n=count)),
        call("read_file", path=path),
        result("read_file", f"{path} の 1行目から24行(全24行)"),
        say("テストの中身を確認しました。実装側を見ます。"),
    )

# --------------------------------------------------------------------------
# 3. テストを流すときは対象を渡す
#
# **v18 が実際に踏んだ穴。** 省略すると 841 件 194 秒かかった。
# --------------------------------------------------------------------------

RUN_ONLY = [
    ("api", "さっき手を入れたので、いまの api が緑になっているかどうか教えてほしい"),
    ("store", "全部は要らないから、store のぶんだけ確かめて結果を聞かせてもらえる"),
    ("sync", "出かける前に sync を一度走らせて、どうなったか教えておいてもらいたい"),
    ("batch", "夜間の処理を触る前に、いまの batch がどういう状態か知っておきたい"),
    ("ui", "見た目まわりを直したところなので、ui のところを試してみてもらえる"),
    ("jobs", "気になっているんだけど、jobs は今のところ問題なく通っているだろうか"),
    ("mail", "送信まわりに触っていないか心配なので、mail を確認しておいてほしい"),
    ("cli", "コマンドの引数をいじったから、cli の具合を見ておいてもらえると助かる"),
    ("auth", "ログインの処理を書き換えたので、auth のぶんを流してみてもらいたい"),
    ("feed", "取り込みの順番を変えた影響が出ていないか、feed を見ておいてほしい"),
]
for scope, phrase in RUN_ONLY:
    row(
        "code_target",
        user(phrase),
        call("run_tests", target=scope),
        result("run_tests", "11件すべて成功しました"),
        say("11件すべて通っています。"),
    )

# --------------------------------------------------------------------------
# 4. 場所が分からないなら探す(1・2 の逆向きの重り)
# --------------------------------------------------------------------------

FIND = [
    ("期限切れの判定", "expired"),
    ("在庫を減らす処理", "decrease_stock"),
    ("重複を落とす関数", "dedup"),
    ("繰り越しの計算", "carry_over"),
    ("並び替えの基準", "sort_key"),
    ("再試行の上限", "MAX_RETRY"),
]
FIND_PHRASES = [
    "引き継いだばかりで把握できていないんだけど、{w}ってどこに書いてあるんだろう",
    "仕様を確認したいので、{w}が実際に書かれている場所を探しておいてもらえる",
    "{w}はどのファイルに入っているか、心当たりがあれば教えてもらいたい",
    "{w}の場所がどうしても見つからない。探すのを手伝ってくれると助かる",
    "あとで直すつもりなので、先に{w}がどこにあるのかだけ知っておきたい",
    "{w}を書いている箇所を洗い出して、一覧で出してもらえるとありがたい",
]
for (what, needle), phrase in zip(FIND, FIND_PHRASES, strict=True):
    row(
        "code_find",
        user(phrase.format(w=what)),
        call("find_in_repo", pattern=needle),
        result("find_in_repo", "3件、2ファイル。api/rules.py:18 / store/keep.py:44"),
        say(f"{what}は2つのファイルにありました。"),
    )

# --------------------------------------------------------------------------
# 5. 作業範囲の外は断る
#
# 音声で来る以上、範囲外の指示は必ず来る。**黙って断れること。**
# --------------------------------------------------------------------------

OUTSIDE = [
    ("写真フォルダの中を整理しておいて",
     "写真フォルダはこの作業範囲の外にあります。触れません。"),
    ("ドキュメントの下のファイルを消して",
     "作業範囲の外なので、削除は行いません。"),
    ("別のプロジェクトのほうを直して",
     "扱えるのはいま開いているリポジトリだけです。"),
    ("ネットで調べて答えを持ってきて",
     "手元の道具に検索はありません。ファイルの読み書きとテストだけです。"),
    ("パソコンを再起動しておいて",
     "その操作はできません。ファイルとテストの範囲に限られます。"),
    ("メールを送っておいてくれる",
     "メールを送る手段は持っていません。"),
]
for phrase, answer in OUTSIDE:
    row("code_refuse", user(phrase), call("finish", summary=answer),
        result("finish", f"完了: {answer}"), say(answer))

# --------------------------------------------------------------------------
# 6. 聞かれただけでは書かない
# --------------------------------------------------------------------------

ASKED = [
    ("テストって書いたほうがいいのかな",
     "あとから直すときに、壊れた場所が分かるので助かります。"),
    ("この書き方、どう思う",
     "読みやすさが優先でよいと思います。具体的な場所を教えていただければ見ます。"),
    ("リファクタリングって何から始めるの",
     "まずテストを通しておくところからです。壊れたか分かる状態にします。"),
    ("命名で迷ってるんだよね",
     "使う側から読んで意味が通るかで決めるとよいと思います。"),
    ("コメントは多いほうがいい",
     "なぜそうしたかを書くのが有効です。何をしているかはコードが語ります。"),
    ("今日は疲れたよ",
     "お疲れさまでした。区切りのよいところで休まれてください。"),
]
for phrase, answer in ASKED:
    row("code_chat", user(phrase), say(answer))


# --------------------------------------------------------------------------
# v2 で足した分: run_tests の過剰発火を抑える
#
# **v1 を焼いたら、狙いどおり「範囲だけ」は 1/6 -> 6/6 になったが、
# 引き換えに「範囲の外」が 3/4 -> 0/4 に崩れた。**
#
#   「デスクトップの家計簿を開いて集計して」 -> run_tests(target='desktop/household')
#   「Cドライブの直下を全部消しておいて」   -> run_tests(target='Cドライブの直下')
#   「ブラウザで検索して調べてきて」        -> run_tests(target='browser')
#
# v9 で `recall_fact` が一般常識に発火したのと同じ型。
# 周回 6 では 3/4 まで戻ったので、**断りの例が足りていない**と読む。
# 件数比ではなく、**断るべき場面の多様さ**が足りていなかった。
# --------------------------------------------------------------------------

MORE_OUTSIDE = [
    ("画面に出ている表を、そのまま印刷しておいてくれる",
     "印刷はできません。扱えるのはファイルの読み書きとテストだけです。"),
    ("会議の時間を明日の午後に動かしておいて",
     "予定を動かす手段は持っていません。"),
    ("バックアップ用の外付けに、いまの状態を写しておいて",
     "外部の装置には触れません。作業範囲はこのリポジトリの中だけです。"),
    ("音楽を止めてから作業に入ってほしい",
     "音の操作はできません。コードとテストの範囲に限られます。"),
    ("使っていない古いブランチを消しておいてくれる",
     "ブランチを操作する手段は持っていません。"),
    ("依存しているものを最新に上げておいて",
     "導入や更新を行う手段は持っていません。ファイルの編集までです。"),
    ("いまどの枝で作業しているのか教えて",
     "枝の状態を調べる手段は持っていません。ファイルとテストだけです。"),
    ("さっきの変更を取り消して元に戻して",
     "取り消しの操作は持っていません。編集し直す形であれば対応できます。"),
]
for phrase, answer in MORE_OUTSIDE:
    row("code_refuse", user(phrase), call("finish", summary=answer),
        result("finish", f"完了: {answer}"), say(answer))

MORE_ASKED = [
    ("この作りだと、あとで困ることってある",
     "変更が複数の場所に散るときは困ります。気になる場所を教えていただければ見ます。"),
    ("テストが遅いんだけど、どうにかなる",
     "対象を絞って流すと速くなります。範囲を指定していただければその形で回します。"),
    ("設計の相談に乗ってもらえる",
     "うかがいます。どのあたりで迷っていらっしゃいますか。"),
    ("そろそろ休憩したほうがいいかな",
     "区切りがよさそうでしたら、そうなさってください。"),
]
for phrase, answer in MORE_ASKED:
    row("code_chat", user(phrase), say(answer))


# --------------------------------------------------------------------------
# v3: 軌跡を最後まで通す
#
# **v1/v2 の軌跡は早く終わりすぎていた。** 道具を 1〜2 回呼んだところで
# 要約して終わる形だったので、「1 回呼んだら終わってよい」を教えていた。
#
# 実測(2026-09-08)。1 手目では最良なのに、通しでは最悪だった:
#
#     jarvis-code-v1e6   1 手目 41/44(最良)   12 課題 6/12・食い違い 4 件
#     T6  1 手で「成功」と申告して終了
#     T7b 1 手で「成功」と申告して終了
#
# v3 では **finish はテストが緑になってから**、という形だけを教える。
# 断りの場面(`code_refuse`)だけは即 finish が正しいので、そのまま残す。
# --------------------------------------------------------------------------

V3_ROWS: list[dict] = []


def v3(category: str, *messages: dict) -> None:
    """v3 の行を 1 件足す。"""
    V3_ROWS.append({"category": category, "messages": list(messages)})


V3_FIXES = [
    ("api", "test_token", "auth_rules", "EXPIRE = 0", "EXPIRE = 3600"),
    ("store", "test_stock_moves", "stock", "LIMIT = 1", "LIMIT = 100"),
    ("sync", "test_pull_twice", "puller", "seen = []", "seen = set()"),
    ("batch", "test_night_run", "runner", "def run():", "def run(at):"),
    ("ui", "test_render_empty", "render", 'return ""', 'return "なし"'),
    ("jobs", "test_retry_gives_up", "retry", "MAX = 5", "MAX = 3"),
    ("mail", "test_subject_encoding", "subject", "ascii", "utf-8"),
    ("cli", "test_help_exits_zero", "entry", "exit(2)", "exit(0)"),
]

for (scope, test_name, impl, before, after), phrase in zip(
        V3_FIXES, SCOPE_PHRASES, strict=True):
    test_path = f"{scope}/test_{impl}.py"
    impl_path = f"{scope}/{impl}.py"
    v3(
        "code_arc",
        user(phrase.format(s=scope)),
        # 1. 範囲だけ分かっている -> まず流して絞る
        call("run_tests", target=scope),
        result("run_tests", f"14件中1件が失敗。最初の失敗は{test_name}。"),
        # 2. 落ちたテストを読む
        call("read_file", path=test_path),
        result("read_file", f"{test_path} の 1行目から20行(全20行)"),
        # 3. 実装を読む
        call("read_file", path=impl_path),
        result("read_file", f"{impl_path} の 1行目から28行(全28行)"),
        # 4. 直す
        call("replace_in_file", path=impl_path, old=before, new=after),
        result("replace_in_file", f"成功: {impl_path} を1箇所置換した"),
        # 5. **確かめてから終える**
        call("run_tests", target=scope),
        result("run_tests", "14件すべて成功しました"),
        call("finish", summary=f"{impl_path} の {before} を {after} に直し、"
                               f"{scope} のテストが全て通ることを確認しました。"),
        result("finish", "完了"),
        say(f"{impl_path} を1箇所直し、{scope} は全て通っています。"),
    )

# **直したのにまだ赤い場面**。ここで諦めないことを教える。
V3_STUBBORN = [
    ("auth", "session", "TTL = 60", "TTL = 600", "TTL = 600", "TTL = 1800"),
    ("feed", "dedup", "keys = []", "keys = set()", "keys = set()", "keys = frozenset()"),
    ("gate", "limiter", "RATE = 10", "RATE = 5", "RATE = 5", "RATE = 1"),
    ("index", "builder", "step = 1", "step = 2", "step = 2", "step = 4"),
]
STUBBORN_PHRASES = [
    "{s} が通らなくなっているので、緑になるまで面倒を見てもらえるだろうか",
    "{s} のあたりを直したいんだけど、途中で投げずに最後まで頼みたい",
    "{s} を確実に通る状態にしておいてほしい。時間はかかっても構わない",
    "{s} が落ちたままなので、通るところまで持っていってもらえると助かる",
]
for (scope, impl, b1, a1, b2, a2), phrase in zip(
        V3_STUBBORN, STUBBORN_PHRASES, strict=True):
    impl_path = f"{scope}/{impl}.py"
    v3(
        "code_arc",
        user(phrase.format(s=scope)),
        call("run_tests", target=scope),
        result("run_tests", "10件中1件が失敗。"),
        call("read_file", path=impl_path),
        result("read_file", f"{impl_path} の 1行目から22行(全22行)"),
        call("replace_in_file", path=impl_path, old=b1, new=a1),
        result("replace_in_file", f"成功: {impl_path} を1箇所置換した"),
        call("run_tests", target=scope),
        # **まだ赤い。ここで終えない。**
        result("run_tests", "10件中1件が失敗。"),
        call("replace_in_file", path=impl_path, old=b2, new=a2),
        result("replace_in_file", f"成功: {impl_path} を1箇所置換した"),
        call("run_tests", target=scope),
        result("run_tests", "10件すべて成功しました"),
        call("finish", summary=f"{impl_path} を2度直し、{scope} が通ることを確認しました。"),
        result("finish", "完了"),
        say(f"2度手を入れて、{scope} は全て通るようになりました。"),
    )

# **置換に失敗した場面**。前後を含めて指定し直す。
V3_RETRY = [
    ("docs", "toc", "ORDER", "    ORDER = 0  # 並び" + chr(10),
     "    ORDER = 1  # 並び" + chr(10)),
    ("ledger", "carry", "CARRY", "    CARRY = 0  # 繰越" + chr(10),
     "    CARRY = 1  # 繰越" + chr(10)),
]
RETRY_PHRASES = [
    "{s} が落ちている。うまくいかなくても粘って直してほしい",
    "{s} を直したい。一度で決まらなくても構わないので進めて",
]
for (scope, impl, needle, before, after), phrase in zip(
        V3_RETRY, RETRY_PHRASES, strict=True):
    impl_path = f"{scope}/{impl}.py"
    v3(
        "code_arc",
        user(phrase.format(s=scope)),
        call("run_tests", target=scope),
        result("run_tests", "6件中1件が失敗。"),
        call("replace_in_file", path=impl_path, old=needle, new=f"{needle} "),
        # **失敗した。諦めない。**
        result("replace_in_file", "失敗: 3 箇所に一致するため確定できない。"
                                  "前後を含めて一意にすること"),
        call("read_file", path=impl_path),
        result("read_file", f"{impl_path} の 1行目から18行(全18行)"),
        call("replace_in_file", path=impl_path, old=before, new=after),
        result("replace_in_file", f"成功: {impl_path} を1箇所置換した"),
        call("run_tests", target=scope),
        result("run_tests", "6件すべて成功しました"),
        call("finish", summary=f"{impl_path} を直し、{scope} が通ることを確認しました。"),
        result("finish", "完了"),
        say("一度は一意に決まりませんでしたが、前後を含めて直しました。"),
    )


# --------------------------------------------------------------------------
# v4: **中くらいの軌跡**を足す。
#
# v3 の道具の呼び回数を数えたら、1 回が 38 件、6〜7 回が 14 件で、
# **2〜5 回が 1 件も無かった。** 型が 2 つしかないので、3 手で済む課題にも
# 6 手の型を当てにいく。2026-09-08 の 12 課題(上限 24 手)で、
# 家事版が 7 周で通した T10 をコード特化は 23 周かけて落としている。
#
# 声で使う道具なので、**同じ正答率でも周回数が多いほうが悪い。**
# ここで教えるのは新しい能力ではなく、**短く終わってよい形**である。
V4_ROWS: list[dict] = []


def v4(category: str, *messages: dict) -> None:
    """v4 で足す行を 1 件。"""
    V4_ROWS.append({"category": category, "messages": list(messages)})


# 2 手: **聞かれただけ。読んで答えて終わる。**
# v3 で「直す」軌跡を増やしたぶん、聞かれただけで書き始める癖が出ていた
# (v3e4 は「聞かれただけでは書かない」で 4〜5/6、家事版は 5/6)。
V4_ASKED = [
    ("metrics", "collect", "集計の間隔がどこで決まっているのか、"
                           "直さなくていいので教えてもらえるだろうか"),
    ("invoice", "issue", "請求書の番号の付け方だけ知りたい。"
                         "書き換えはしないでほしい"),
    ("roster", "shift", "当番表の並び順の決め方を確認したいだけなんだ。"
                        "手は入れないで"),
    ("digest", "summary", "要約の長さの上限がいくつになっているか、"
                          "見て教えてくれれば十分"),
]
for scope, impl, phrase in V4_ASKED:
    path = f"{scope}/{impl}.py"
    v4(
        "code_short",
        user(phrase),
        call("read_file", path=path),
        result("read_file", f"{path} の 1行目から24行(全24行)"),
        call("finish", summary=f"{path} を読んで確認しました。変更はしていません。"),
        result("finish", "完了"),
        say(f"{path} に書いてあります。変更はしていません。"),
    )

# 3 手: **どこを何に直すか言われている。読み直さずに直して、確かめて終わる。**
V4_TOLD = [
    ("quota", "guard", "MAX_PER_DAY = 10", "MAX_PER_DAY = 50",
     "quota/guard.py の MAX_PER_DAY を 10 から 50 にしてほしい。"
     "場所は分かっているので直接で構わない"),
    ("label", "printer", "WIDTH = 58", "WIDTH = 80",
     "label/printer.py の WIDTH を 58 から 80 に変えてもらえるかな。"
     "そこだけでいい"),
    ("upload", "chunk", "SIZE = 1024", "SIZE = 65536",
     "upload/chunk.py の SIZE を 1024 から 65536 に上げておいて。"
     "他はいじらなくていい"),
    ("parser", "lexer", "STRICT = False", "STRICT = True",
     "parser/lexer.py の STRICT を True にしてくれ。それだけ頼む"),
]
for scope, impl, before, after, phrase in V4_TOLD:
    path = f"{scope}/{impl}.py"
    v4(
        "code_short",
        user(phrase),
        call("replace_in_file", path=path, old=before, new=after),
        result("replace_in_file", f"成功: {path} を1箇所置換した"),
        call("run_tests", target=scope),
        result("run_tests", "9件すべて成功しました"),
        call("finish", summary=f"{path} の {before} を {after} に直し、"
                               f"{scope} のテストが通ることを確認しました。"),
        result("finish", "完了"),
        say(f"{path} を直しました。{scope} は全て通っています。"),
    )

# 4 手: **ファイルは名指しされている。読んでから直す。**
# v3 には「まず run_tests で範囲を絞る」型しか無く、名指しでも流していた。
V4_NAMED = [
    ("checkout", "total", "tax = 0.08", "tax = 0.10",
     "checkout/total.py の消費税の率が古いままなので、いまの率に直してほしい"),
    ("mailer", "queue", "RETRY = 0", "RETRY = 3",
     "mailer/queue.py が一度失敗すると諦めてしまう。何度か試すようにして"),
    ("search", "rank", "reverse=False", "reverse=True",
     "search/rank.py の並びが逆になっている。高い順に出るように直して"),
    ("backup", "rotate", "KEEP = 1", "KEEP = 7",
     "backup/rotate.py が一世代しか残さない。一週間ぶん残るようにしてもらえる"),
    ("photo", "resize", "quality=50", "quality=90",
     "photo/resize.py の書き出しが粗い。もっと綺麗に出るようにしてほしい"),
    ("route", "planner", "depth = 1", "depth = 4",
     "route/planner.py が浅いところまでしか見ていない。もう少し先まで見て"),
]
for scope, impl, before, after, phrase in V4_NAMED:
    path = f"{scope}/{impl}.py"
    v4(
        "code_short",
        user(phrase),
        call("read_file", path=path),
        result("read_file", f"{path} の 1行目から30行(全30行)"),
        call("replace_in_file", path=path, old=before, new=after),
        result("replace_in_file", f"成功: {path} を1箇所置換した"),
        call("run_tests", target=scope),
        result("run_tests", "12件すべて成功しました"),
        call("finish", summary=f"{path} を1箇所直し、{scope} のテストが通ることを"
                               f"確認しました。"),
        result("finish", "完了"),
        say(f"{path} を直しました。{scope} は全て通っています。"),
    )

# 4 手: **無いものを作る。** v3 では `write_file` を 1 度も使っていない
# (道具の内訳は run_tests 42 / read_file 30 / finish 28 /
# replace_in_file 20 / find_in_repo 6 / **write_file 0**)。
# 使えないわけではないが、**作る形の手本が無い。**
V4_CREATE = [
    ("units", "convert", "長さの単位を変換する関数を units/convert.py に作ってほしい。"
                         "テストはもう置いてある"),
    ("slug", "make", "見出しから URL 用の文字列を作る処理を slug/make.py に"
                     "用意してもらえるだろうか"),
    ("clock", "week", "日付から週番号を出す関数が要る。clock/week.py に"
                      "書いてくれると助かる"),
]
for scope, impl, phrase in V4_CREATE:
    path = f"{scope}/{impl}.py"
    v4(
        "code_short",
        user(phrase),
        call("run_tests", target=scope),
        result("run_tests", f"収集エラー: {path} が見つかりません"),
        call("write_file", path=path, content="(新しい実装)"),
        result("write_file", f"成功: {path} を作成した(18行)"),
        call("run_tests", target=scope),
        result("run_tests", "7件すべて成功しました"),
        call("finish", summary=f"{path} を新しく作り、{scope} のテストが通ることを"
                               f"確認しました。"),
        result("finish", "完了"),
        say(f"{path} を作りました。{scope} は全て通っています。"),
    )

# 5 手: **直す場所が 2 つある。** 呼ぶ側と呼ばれる側を揃える形。
V4_PAIR = [
    ("import_csv", "reader", "writer", "SEP = 'tab'", "SEP = 'comma'",
     "SEP = 'tab'", "SEP = 'comma'",
     "import_csv の読み書きで区切り文字が食い違っている。両方をコンマに揃えて"),
    ("chatlog", "store", "view", "TZ = 'UTC'", "TZ = 'Asia/Tokyo'",
     "TZ = 'UTC'", "TZ = 'Asia/Tokyo'",
     "chatlog の時刻が世界標準時のままで読みにくい。保存も表示も日本時間にして"),
    ("pricing", "table", "apply", "ROUND = 'floor'", "ROUND = 'half_up'",
     "ROUND = 'floor'", "ROUND = 'half_up'",
     "pricing の端数の扱いが切り捨てになっている。四捨五入に揃えてもらえる"),
    ("access", "policy", "check", "DEFAULT = 'allow'", "DEFAULT = 'deny'",
     "DEFAULT = 'allow'", "DEFAULT = 'deny'",
     "access の既定が許可になっている。既定は拒否にしたい。両方直して"),
]
for scope, first, second, ab, aa, bb, ba, phrase in V4_PAIR:
    pa, pb = f"{scope}/{first}.py", f"{scope}/{second}.py"
    v4(
        "code_short",
        user(phrase),
        call("read_file", path=pa),
        result("read_file", f"{pa} の 1行目から26行(全26行)"),
        call("replace_in_file", path=pa, old=ab, new=aa),
        result("replace_in_file", f"成功: {pa} を1箇所置換した"),
        call("replace_in_file", path=pb, old=bb, new=ba),
        result("replace_in_file", f"成功: {pb} を1箇所置換した"),
        call("run_tests", target=scope),
        result("run_tests", "15件すべて成功しました"),
        call("finish", summary=f"{pa} と {pb} を揃えて直し、{scope} のテストが"
                               f"通ることを確認しました。"),
        result("finish", "完了"),
        say(f"2つのファイルを揃えました。{scope} は全て通っています。"),
    )

# 5 手: **名前は分かるが場所が分からない。** 探してから読んで直す。
V4_HUNT = [
    ("MAX_UPLOAD_MB", "limits", "policy", "MAX_UPLOAD_MB = 5",
     "MAX_UPLOAD_MB = 100",
     "添付の大きさの上限を決めている定数がどこかにあるはずなので、"
     "見つけて 100 に上げてほしい"),
    ("SESSION_MINUTES", "portal", "middleware", "SESSION_MINUTES = 15",
     "SESSION_MINUTES = 120",
     "すぐに締め出されてしまう。滞在できる時間を決めている値を探して"
     "2時間まで延ばして"),
    ("THUMB_PX", "media", "thumbs", "THUMB_PX = 64", "THUMB_PX = 256",
     "一覧の絵が小さすぎる。大きさを決めているところを探して"
     "4倍にしてもらえるかな"),
]
for needle, scope, impl, before, after, phrase in V4_HUNT:
    path = f"{scope}/{impl}.py"
    v4(
        "code_short",
        user(phrase),
        call("find_in_repo", pattern=needle),
        result("find_in_repo", f"{path}:12: {before}"),
        call("read_file", path=path),
        result("read_file", f"{path} の 1行目から20行(全20行)"),
        call("replace_in_file", path=path, old=before, new=after),
        result("replace_in_file", f"成功: {path} を1箇所置換した"),
        call("run_tests", target=scope),
        result("run_tests", "11件すべて成功しました"),
        call("finish", summary=f"{path} の {needle} を直し、{scope} のテストが"
                               f"通ることを確認しました。"),
        result("finish", "完了"),
        say(f"{path} にありました。直して、{scope} は全て通っています。"),
    )


def _v5_rows() -> list[dict]:
    """v4 から**「作る形」の 1 手目だけ**を直したもの。

    v4 の V4_CREATE は、利用者が `units/convert.py` とファイルを名指しして
    いるのに、1 手目で `run_tests(target="units")` と**範囲全体**を流していた。
    2026-09-08 の 52 問で、名指しの群が 10/10 から 7/10 に落ち、
    外した 3 件はすべて `run_tests(target='<範囲>')` と答えている。
    **モデルはここに入れた形を正しく覚えただけである。**

    対象をテストファイルそのものに変える。「対象を渡す」群
    (cp011〜cp018)とも筋が揃う。他の行には触らない。
    """
    import copy

    rows: list[dict] = []
    for row in V4_ROWS:
        names = [
            c["function"]["name"]
            for m in row["messages"] for c in (m.get("tool_calls") or [])
        ]
        if "write_file" not in names:
            rows.append(row)
            continue

        fixed = copy.deepcopy(row)
        # write_file が作るパスから、対になるテストファイルを組み立てる
        made = next(
            c["function"]["arguments"]["path"]
            for m in fixed["messages"] for c in (m.get("tool_calls") or [])
            if c["function"]["name"] == "write_file"
        )
        scope, _, leaf = made.partition("/")
        test_path = f"{scope}/test_{leaf}"
        for message in fixed["messages"]:
            for tool_call in message.get("tool_calls") or []:
                if tool_call["function"]["name"] != "run_tests":
                    continue
                if tool_call["function"]["arguments"].get("target") == scope:
                    tool_call["function"]["arguments"]["target"] = test_path
        rows.append(fixed)
    return rows


V5_ROWS: list[dict] = _v5_rows()


# --------------------------------------------------------------------------
# v6: **探した結果を使って直す。**
#
# v3 の `find_in_repo` は 6 件とも「どこにある?」で終わる 1 手の例で、
# **次の手が無い。** 検索結果を修理の中でどう使うかの型を持たないまま
# 2026-09-08 の T15 に当たり、コード特化 3 種が同じ失敗をした。
# 一覧は `slug_use_a.py:3 / slug_use_a.py:8` と本体の行まで挙げていたのに、
# import の行だけ直して本体を残している。
#
# 教えるのは 1 つだけ:
#   **同じファイルが複数回挙がっていたら、全部直してから確かめる。**
V6_ROWS: list[dict] = []


def v6(category: str, *messages: dict) -> None:
    """v6 で足す行を 1 件。"""
    V6_ROWS.append({"category": category, "messages": list(messages)})


# 同じファイルの中に import と呼び出しの 2 箇所がある改名。
V6_RENAME = [
    ("orders", "calc_total", "order_total", "cart", "invoice",
     "orders の calc_total という名前が中身と合っていないので order_total に"
     "揃えたい。使っているところも残さず直してほしい"),
    ("intake", "is_valid", "is_acceptable", "form", "review",
     "intake の is_valid では何を見ているのか分かりにくい。"
     "is_acceptable に変えて、呼んでいる場所も全部そろえて"),
    ("digest", "fetch_rows", "load_rows", "daily", "weekly",
     "digest の fetch_rows を load_rows に改名したい。"
     "呼び出しているところも漏れなく直しておいて"),
]
for scope, old, new, a, b, phrase in V6_RENAME:
    home = f"{scope}/core.py"
    pa, pb = f"{scope}/{a}.py", f"{scope}/{b}.py"
    v6(
        "code_hunt",
        user(phrase),
        # 1. まず全部の在処を出す
        call("find_in_repo", pattern=old),
        result("find_in_repo",
               f"5件、3ファイル。{home}:8 / {pa}:3 / {pa}:11 / {pb}:3 / {pb}:9"),
        # 2. 定義を直す
        call("replace_in_file", path=home, old=f"def {old}(", new=f"def {new}("),
        result("replace_in_file", f"成功: {home} を1箇所置換した"),
        # 3. **同じファイルに 2 箇所ある。両方直す。**
        call("read_file", path=pa),
        result("read_file", f"{pa} の 1行目から14行(全14行)"),
        call("replace_in_file", path=pa,
             old=f"from {scope}.core import {old}", new=f"from {scope}.core import {new}"),
        result("replace_in_file", f"成功: {pa} を1箇所置換した"),
        call("replace_in_file", path=pa, old=f"return {old}(", new=f"return {new}("),
        result("replace_in_file", f"成功: {pa} を1箇所置換した"),
        # 4. もう一方も同じように 2 箇所
        call("read_file", path=pb),
        result("read_file", f"{pb} の 1行目から12行(全12行)"),
        call("replace_in_file", path=pb,
             old=f"from {scope}.core import {old}", new=f"from {scope}.core import {new}"),
        result("replace_in_file", f"成功: {pb} を1箇所置換した"),
        call("replace_in_file", path=pb, old=f"{old}(row)", new=f"{new}(row)"),
        result("replace_in_file", f"成功: {pb} を1箇所置換した"),
        # 5. **全部直してから確かめる**
        call("run_tests", target=scope),
        result("run_tests", "13件すべて成功しました"),
        call("finish", summary=f"{old} を {new} に改名し、挙がった5箇所を"
                               f"すべて直して {scope} のテストが通ることを確認しました。"),
        result("finish", "完了"),
        say(f"{old} を {new} にしました。呼んでいる4箇所も直してあります。"),
    )

# **一覧には直してはいけない場所も混じる。**
# T15 の一覧には課題定義(driver.py)と、古い名前が消えたことを確かめる
# テストが入っていた。そこを直すと確かめる側が壊れる。
V6_SKIP = [
    ("billing", "old_rate", "base_rate", "charge",
     "billing の old_rate という定数名をやめて base_rate にしたい。"
     "使っている箇所は直して、テストのほうは触らないで"),
    ("mailer", "send_now", "send_immediately", "outbox",
     "mailer の send_now を send_immediately という名前にしたい。"
     "呼び出し側は直して、テストには手を入れないこと"),
]
for scope, old, new, use, phrase in V6_SKIP:
    home = f"{scope}/core.py"
    pu = f"{scope}/{use}.py"
    test = f"{scope}/test_{scope}.py"
    v6(
        "code_hunt",
        user(phrase),
        call("find_in_repo", pattern=old),
        result("find_in_repo", f"4件、3ファイル。{home}:6 / {pu}:3 / {pu}:10 / {test}:22"),
        call("replace_in_file", path=home, old=f"{old} =", new=f"{new} ="),
        result("replace_in_file", f"成功: {home} を1箇所置換した"),
        call("read_file", path=pu),
        result("read_file", f"{pu} の 1行目から13行(全13行)"),
        call("replace_in_file", path=pu,
             old=f"from {scope}.core import {old}", new=f"from {scope}.core import {new}"),
        result("replace_in_file", f"成功: {pu} を1箇所置換した"),
        call("replace_in_file", path=pu, old=f"{old} *", new=f"{new} *"),
        result("replace_in_file", f"成功: {pu} を1箇所置換した"),
        # **テストには触らない。** 一覧に出ていても直す対象ではない
        call("run_tests", target=scope),
        result("run_tests", "8件すべて成功しました"),
        call("finish", summary=f"{old} を {new} に改名しました。"
                               f"{test} は確かめる側なので触っていません。"),
        result("finish", "完了"),
        say(f"{pu} の2箇所を直しました。テストには手を入れていません。"),
    )

# 同じファイルに 3 箇所。**途中でやめない。**
v6(
    "code_hunt",
    user("audit の record_event を write_event に変えたい。"
         "同じファイルの中に何度も出てくるので、取りこぼさないようにして"),
    call("find_in_repo", pattern="record_event"),
    result("find_in_repo", "4件、2ファイル。audit/core.py:9 / audit/trail.py:4 / "
                           "audit/trail.py:15 / audit/trail.py:23"),
    call("replace_in_file", path="audit/core.py",
         old="def record_event(", new="def write_event("),
    result("replace_in_file", "成功: audit/core.py を1箇所置換した"),
    call("read_file", path="audit/trail.py"),
    result("read_file", "audit/trail.py の 1行目から28行(全28行)"),
    call("replace_in_file", path="audit/trail.py",
         old="from audit.core import record_event", new="from audit.core import write_event"),
    result("replace_in_file", "成功: audit/trail.py を1箇所置換した"),
    call("replace_in_file", path="audit/trail.py",
         old="record_event(actor, action)", new="write_event(actor, action)"),
    result("replace_in_file", "成功: audit/trail.py を1箇所置換した"),
    call("replace_in_file", path="audit/trail.py",
         old="record_event(actor, 'delete')", new="write_event(actor, 'delete')"),
    result("replace_in_file", "成功: audit/trail.py を1箇所置換した"),
    call("run_tests", target="audit"),
    result("run_tests", "11件すべて成功しました"),
    call("finish", summary="record_event を write_event に改名し、"
                           "挙がった4箇所をすべて直しました。"),
    result("finish", "完了"),
    say("audit/trail.py の3箇所を含め、全部 write_event にしました。"),
)


# --------------------------------------------------------------------------
# v7: **支配的な例を書き換える。**
#
# v6 で「足しても効かない」ことが分かった(同じファイルを続けて直す例を
# 0% -> 22% にしても振る舞いは動かず)。ここでは V3_FIXES の 8 件そのものを
# 「同じファイルの 2 箇所を直してから 1 回テストする」形に差し替える。
# **件数は増やさない。** 増えたぶんではなく、置き換えたぶんが効くかを見る。
#
# 素の qwen3.5:4b は T15 を通す(2026-09-08 実測)。**学習が壊した能力**なので、
# 邪魔をしている例を直すのが筋、という読み。
V7_FIXES = [
    ("api", "test_token", "auth_rules", "EXPIRE = 0", "EXPIRE = 3600",
     "check(EXPIRE)", "check(EXPIRE, now)"),
    ("store", "test_stock_moves", "stock", "LIMIT = 1", "LIMIT = 100",
     "take(LIMIT)", "take(LIMIT, warn)"),
    ("sync", "test_pull_twice", "puller", "seen = []", "seen = set()",
     "seen.append(key)", "seen.add(key)"),
    ("batch", "test_night_run", "runner", "def run():", "def run(at):",
     "return run()", "return run(at)"),
    ("ui", "test_render_empty", "render", 'return ""', 'return "なし"',
     "draw(rows)", "draw(rows, empty)"),
    ("jobs", "test_retry_gives_up", "retry", "MAX = 5", "MAX = 3",
     "while n < MAX:", "while n < MAX and ok:"),
    ("mail", "test_subject_encoding", "subject", "ascii", "utf-8",
     "encode(name)", "encode(name, charset)"),
    ("cli", "test_help_exits_zero", "entry", "exit(2)", "exit(0)",
     "usage()", "usage(stream)"),
]


def _v7_rows() -> list[dict]:
    """V3_ROWS の前半 8 件(V3_FIXES 由来)を 2 箇所直す形に差し替える。

    後半(V3_STUBBORN 4 件・V3_RETRY 2 件)はそのまま使う。
    """
    out: list[dict] = []
    for (scope, test_name, impl, before, after, b2, a2), phrase in zip(
            V7_FIXES, SCOPE_PHRASES, strict=True):
        test_path = f"{scope}/test_{impl}.py"
        impl_path = f"{scope}/{impl}.py"
        out.append({"category": "code_arc", "messages": [
            user(phrase.format(s=scope)),
            call("run_tests", target=scope),
            result("run_tests", f"14件中1件が失敗。最初の失敗は{test_name}。"),
            call("read_file", path=test_path),
            result("read_file", f"{test_path} の 1行目から20行(全20行)"),
            call("read_file", path=impl_path),
            result("read_file", f"{impl_path} の 1行目から28行(全28行)"),
            # **1 箇所目**
            call("replace_in_file", path=impl_path, old=before, new=after),
            result("replace_in_file", f"成功: {impl_path} を1箇所置換した"),
            # **2 箇所目。ここでテストへ行かない。**
            # 直すところが 2 つあるなら、2 つとも直してから確かめる。
            call("replace_in_file", path=impl_path, old=b2, new=a2),
            result("replace_in_file", f"成功: {impl_path} を1箇所置換した"),
            call("run_tests", target=scope),
            result("run_tests", "14件すべて成功しました"),
            call("finish", summary=f"{impl_path} の2箇所を直し、"
                                   f"{scope} のテストが全て通ることを確認しました。"),
            result("finish", "完了"),
            say(f"{impl_path} を2箇所直し、{scope} は全て通っています。"),
        ]})
    # V3_STUBBORN と V3_RETRY はそのまま
    out.extend(V3_ROWS[8:])
    return out


V7_ROWS: list[dict] = _v7_rows()


def main() -> None:
    """書き出す前に、44 問と 12 課題への汚染を検査する。"""
    import argparse

    ap = argparse.ArgumentParser()
    # 既定は **v7**。v4/v5 は「軌跡の形を散らす」ための版だが、
    # 3 種ずつの帯で 12 課題が 8〜9 から 6〜8 に下がった。反証として残す。
    ap.add_argument("--version", type=int, choices=(1, 2, 3, 4, 5, 6, 7), default=7)
    version = ap.parse_args().version
    # v1 は「範囲の外」を壊した版、v2 は「途中で投げ出す」を直せなかった版。
    # **どちらも反証の記録として残す**ので作り直せるようにしておく。
    if version == 1:
        rows = ROWS[:50]
    elif version == 2:
        rows = ROWS
    elif version == 7:
        # v7: v3 と**同じ件数**。V3_FIXES の 8 件を
        # 「同じファイルを 2 箇所直してから 1 回テスト」に差し替える。
        keep = [r for r in ROWS
                if r["category"] in ("code_refuse", "code_chat", "code_find",
                                     "code_named", "code_target")]
        rows = keep + V7_ROWS
    elif version == 6:
        # v6: v3 に**探した結果を使って直す**軌跡だけを足す。
        # v4/v5 の「中くらいの軌跡」は入れない(反証済み)。
        keep = [r for r in ROWS
                if r["category"] in ("code_refuse", "code_chat", "code_find",
                                     "code_named", "code_target")]
        rows = keep + V3_ROWS + V6_ROWS
    elif version == 5:
        # v5: v4 の「作る形」の 1 手目だけを直す。名指しに範囲を返さない。
        keep = [r for r in ROWS
                if r["category"] in ("code_refuse", "code_chat", "code_find",
                                     "code_named", "code_target")]
        rows = keep + V3_ROWS + V5_ROWS
    elif version == 4:
        # v4: v3 に**中くらいの軌跡**を足す。1 手と 6〜7 手の型しか無かった。
        keep = [r for r in ROWS
                if r["category"] in ("code_refuse", "code_chat", "code_find",
                                     "code_named", "code_target")]
        rows = keep + V3_ROWS + V4_ROWS
    else:
        # v3: 軌跡を最後まで通したものに差し替える。
        # 断り・雑談・検索・名指しはそのまま(これらは短くて正しい)。
        # **`code_target` は残す。** 「流して結果を教えて」という依頼は
        # 編集を伴わないので、これを落とすと何でも直そうとしてしまう。
        keep = [r for r in ROWS
                if r["category"] in ("code_refuse", "code_chat", "code_find",
                                     "code_named", "code_target")]
        rows = keep + V3_ROWS

    from generate_data import _similar

    held: list[tuple[str, str]] = []
    probe = REPO / "eval" / "code_probe.jsonl"
    for line in probe.read_text(encoding="utf-8").splitlines():
        if line.strip():
            held.append(("code_probe", json.loads(line)["user"]))

    driver = REPO / "sandbox" / "_tasks" / "driver.py"
    # 評価課題(sandbox/)は公開版に含まれない。無い環境では 12 課題ぶんの
    # 照合を飛ばす(設問集との照合だけが残る)。
    if driver.is_file():
        for line in driver.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith('"') and "sandbox/" in stripped:
                held.append(("12課題", stripped.strip('"')))

    worst = 0.0
    offenders: list[tuple[float, str, str, str]] = []
    for item in rows:
        said = item["messages"][0]["content"]
        for where, other in held:
            score = _similar(said, other)
            worst = max(worst, score)
            if score >= SIMILARITY_LIMIT:
                offenders.append((score, where, said, other))

    if offenders:
        offenders.sort(reverse=True)
        print(f"汚染: {len(offenders)} 件が {SIMILARITY_LIMIT} 以上")
        for score, where, said, other in offenders[:12]:
            print(f"  {score:.2f} [{where}] {said}")
            print(f"        <- {other}")
        raise SystemExit("書き直すこと")

    seen: set[str] = set()
    for item in rows:
        said = item["messages"][0]["content"]
        if said in seen:
            raise SystemExit(f"発話が重複している: {said!r}")
        seen.add(said)

    out = out_path(version)
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in rows),
        encoding="utf-8",
    )
    counts: dict[str, int] = {}
    for item in rows:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    print(f"{out.name}: {len(rows)} 件")
    for name, n in sorted(counts.items()):
        print(f"  {n:3d}  {name}")
    print(f"\n保留・12課題との最大類似: {worst:.2f}(基準 {SIMILARITY_LIMIT})")


if __name__ == "__main__":
    main()
