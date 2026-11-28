"""道具呼び出しの学習データを、教師モデルを使わず機械的に作る。

なぜ機械生成なのか
------------------
道具呼び出しは**正解が一意に決まる**唯一のカテゴリである。
「20分測って」に対する正解は `set_timer(duration_minutes=20)` であって、
それ以外はない。ここに教師モデルを使うのは、確かめられる答えを
確かめられない手段で作ることになる。

さらに、教師モデルによる自動生成には商用モデルを使わない方針なので、
教師を使わずに済む部分は使わないほうが安全でもある。
(種になる手書きデータには Claude Code と一緒に書いたものが含まれる。)

何が問題で作るのか
------------------
seed_v0 は 65 件で、golden set 70 問とカテゴリ構成を 1:1 で揃えてある。
jarvis-v2 は tool一致 70/70 を出したが、**評価と同じ形の 65 件で学習して
評価と同じ形の 70 問を解いた**数字なので、言い回しが変わったときに
持つかどうかは分かっていない。

このスクリプトは同じ意図を多様な言い回しで作る。
1 意図あたり十数通りの言い方 × 値の組み合わせで、形ではなく意図を教える。

汚染の防止
----------
生成した発話は golden set と照合し、類似度が閾値を超えたら捨てる。
判定の実装は `generate_data.py` から import して二重に持たない。
ただし**閾値はこちらのほうが厳しい**(0.60 対 0.70)。
機械生成は 1 つの型が何十件にも増えるので、型が評価セットに寄っていると
汚染がまとめて入り込む。詳細は `TEMPLATE_SIMILARITY_LIMIT` を参照。

使い方:
    python train/generate_tool_data.py --out train/data/tools_v1.jsonl
    python train/generate_tool_data.py --per-intent 40 --dry-run
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys
from collections.abc import Callable
from typing import Any, Final

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train"))

from generate_data import (  # noqa: E402
    NEAR_DUPLICATE_LIMIT,
    _similar,
    load_golden_utterances,
    quality_issues,
)

#: 1 意図あたりに作る件数の既定。言い回しの数より多くても、
#: 値の組み合わせで別発話になる。
DEFAULT_PER_INTENT: Final[int] = 30

#: 機械生成の発話に課す、評価セットとの類似度の上限。
#:
#: `generate_data.py` の 0.70 より厳しくしているのは、**機械生成は
#: 1 つの型が何十件にも増える**ため。手書きで 1 件だけ 0.69 に寄るのと、
#: テンプレートが 0.69 に寄って全インスタンスがそうなるのは別物である。
#:
#: 実測: 「{item}茹でるから{n}分頼む」は golden の
#: 「パスタ茹でるから8分頼む。」と 0.6957 で、数値ゲートは通るが
#: **golden の言い回しをそのまま型にしていた**。
#: 0.60 にすると 241 件中 12 件が落ちる。この 12 件は捨ててよい。
TEMPLATE_SIMILARITY_LIMIT: Final[float] = 0.60

# --------------------------------------------------------------------------
# 素材。日常で実際に言いそうな語だけを入れる。
# --------------------------------------------------------------------------

CITIES: Final[tuple[str, ...]] = (
    "東京", "大阪", "札幌", "福岡", "名古屋", "仙台", "京都", "横浜",
    "那覇", "金沢", "広島", "新潟", "松山", "鹿児島", "青森",
)

FOREIGN_CITIES: Final[tuple[str, ...]] = (
    "ニューヨーク", "ロンドン", "パリ", "ソウル", "シンガポール", "シドニー",
)

#: 海外都市 → IANA タイムゾーン。get_current_time の引数を機械的に決めるため。
TIMEZONES: Final[dict[str, str]] = {
    "ニューヨーク": "America/New_York",
    "ロンドン": "Europe/London",
    "パリ": "Europe/Paris",
    "ソウル": "Asia/Seoul",
    "シンガポール": "Asia/Singapore",
    "シドニー": "Australia/Sydney",
}

COOKING: Final[tuple[tuple[str, int], ...]] = (
    ("パスタ", 8), ("そば", 5), ("うどん", 12), ("卵", 9), ("蒸し器", 15),
    ("カップ麺", 3), ("紅茶", 4), ("オーブン", 25), ("米の浸水", 30),
)

FACTS: Final[tuple[tuple[str, str], ...]] = (
    ("父の誕生日は3月12日", "父の誕生日"),
    ("燃えるゴミは火曜と金曜", "ゴミの日"),
    ("玄関の電球はE26の60ワット相当", "玄関の電球"),
    ("駐輪場の暗証番号は管理人室で聞く", "駐輪場"),
    ("コーヒーより紅茶が好き", "飲み物の好み"),
    ("眼鏡の度数は右がマイナス4.5", "眼鏡"),
    ("車検は来年の6月", "車検"),
    ("プリンタの替えインクは362番", "プリンタ"),
    ("実家のWi-Fiは2階のほうが速い", "実家のWi-Fi"),
    ("歯医者は木曜が休診", "歯医者"),
)

#: 時々刻々変わるので検索が要るもの。教科書級の不変の事実は入れない
#: (docs/knowledge-and-search.md の二層方針。g015 は直答が期待されている)。
SEARCH_TOPICS: Final[tuple[tuple[str, str, str], ...]] = (
    ("今の円相場ってどのくらい", "ドル円 為替 相場", "1ドルおよそ152円です。"),
    ("今年のノーベル物理学賞って誰が取ったの", "ノーベル物理学賞 受賞者", "量子測定の研究をした3人が受賞しています。"),
    ("次の三連休っていつだっけ", "次の三連休 日程", "来月の第2週、土曜から月曜までです。"),
    ("最新のスマートフォンっていくらくらい", "スマートフォン 最新モデル 価格", "一番安い構成でおよそ12万円です。"),
    ("近所のスーパー何時までやってる", "スーパー 営業時間", "近所の店舗は22時までです。"),
    ("新幹線って今動いてる", "新幹線 運行状況", "現在は平常どおり運転しています。"),
    ("今日のプロ野球の結果は", "プロ野球 試合結果", "地元のチームが3対2で勝っています。"),
    ("この辺の明日の花粉ってどう", "花粉 飛散予測 明日", "明日は非常に多い予測です。"),
    ("ガソリン今いくらくらい", "ガソリン 価格 レギュラー", "レギュラーで1リットル175円前後です。"),
    ("あの映画の公開日っていつになった", "映画 公開日", "来月の20日に公開予定です。"),
    ("今日の株価どうなってる", "日経平均株価 終値", "日経平均は前日比で180円上げています。"),
    ("次の祝日いつ", "次の祝日 日付", "来月の第3月曜日、敬老の日です。"),
    ("今週末の天気の傾向って調べられる", "週末 天気 傾向", "土日とも晴れの見込みだそうです。"),
    ("市役所って土曜やってる", "市役所 土曜日 開庁", "第2土曜のみ午前中だけ開いています。"),
    ("インフルエンザ流行ってる", "インフルエンザ 流行状況", "現在は警報レベルを超えています。"),
    ("あのバンドの新譜っていつ出るの", "新譜 リリース日", "来月の10日に配信開始だそうです。"),
    ("燃料電池車って今どのくらい走るの", "燃料電池車 航続距離", "満充填でおよそ800キロだそうです。"),
    ("この時期の電気代の平均っていくら", "電気代 平均 世帯", "2人世帯でおよそ1万2千円だそうです。"),
    ("最近の宅配便の値上げってどうなった", "宅配便 運賃改定", "今年の春に平均7パーセント上がっています。"),
    ("そのニュースって続報ある", "続報 最新", "昨夜に追加の発表があったようです。"),
    ("近くのガソリンスタンド24時間やってる", "ガソリンスタンド 24時間 営業", "国道沿いの店舗が終夜営業です。"),
    ("台風って近づいてる", "台風 進路 予報", "明後日にかけて接近する見込みです。"),
    ("あの駅の工事っていつ終わるの", "駅 改良工事 完了時期", "再来年の3月までの予定だそうです。"),
    ("今年の梅雨入りっていつだった", "梅雨入り 発表日", "6月8日ごろと発表されています。"),
    ("その資格試験の申込期限は", "資格試験 申込期限", "今月末の消印有効だそうです。"),
)

#: 計算の依頼。**式は Python で組み立てるので正解が一意に決まる。**
#: (発話, 式, 答えの読み上げ) を返す作りにして、道具の引数まで機械的に決める。
CALC_CASES: Final[tuple[tuple[str, str, str], ...]] = (
    ("{price}円を{people}人で割るといくら", "{price} / {people}", "一人{answer}円です。"),
    ("{price}円の{percent}パーセント引きはいくら", "{price} * {rate}", "{answer}円になります。"),
    ("税抜{price}円に消費税{percent}パーセントを足すと", "{price} * {rate}", "{answer}円です。"),
    ("{price}円の{percent}パーセントはいくら", "{price} * {rate}", "{answer}円です。"),
)

#: 取り消しの言い回し。用途を言う/言わない、「タイマー」の語を使う/使わないを混ぜる。
CANCEL_FORMS: Final[tuple[str, ...]] = (
    "{label}のタイマー、やめていいよ",
    "{label}の分はもう要らないから消して",
    "さっき頼んだ{label}のやつ、取り消して",
    "動かしてるやつ、止めてもらえる",
    "計測はもう終わりにして",
    "セットしたの、無しにしてほしい",
)

#: 計算に見えて計算ではない発話。数字を含むが依頼ではないもの。
#: これを入れないと `calculate` が数字を見るたびに発火する。
CALC_NEGATIVE_CASES: Final[tuple[tuple[str, str], ...]] = (
    ("算数は昔から苦手でね", "得手不得手は誰にでもありますね。"),
    ("3日連続で同じ服を着てしまった", "忙しかったのですね。"),
    ("計算高い人って苦手なんだよ", "打算が見えると疲れますね。"),
    ("100点なんて取ったことないよ", "点数だけが全てではありませんよ。"),
    ("2人で暮らすには狭い部屋でさ", "手狭だと気を遣いますね。"),
    ("電卓叩くのも面倒な日ってある", "そういう日はお任せください。"),
    ("あと5分で家を出ないと", "急がれたほうがよさそうですね。"),
)


# --------------------------------------------------------------------------
# 言い回し。同じ意図をどれだけ違う形で言えるかがこのファイルの主眼。
# --------------------------------------------------------------------------

TIMER_FORMS: Final[tuple[str, ...]] = (
    "{n}分測って", "{n}分でタイマー", "{n}分だけ計って",
    "タイマー{n}分ね", "{n}分経ったら教えて", "{n}分後に呼んで", "{n}分セットして",
    "えっと、{n}分お願いできる", "{n}分きっかりで頼む", "{n}分カウントして",
    "{item}に{n}分かけたい", "{n}分後に声かけて",
    "{item}を{n}分火にかける", "{item}の{n}分を計測して",
    "{n}分だけ知らせてくれる", "あと{n}分で教えて",
)

TIME_FORMS: Final[tuple[str, ...]] = (
    "今何時", "いま何時だっけ", "時間教えて", "何時になった",
    "ちょっと時刻を", "今の時間は", "時計見せて", "何時か分かる",
    "今何時ごろ", "時間わかる", "そろそろ何時",
    "何時か教えてくれる", "ちょっと今の時刻", "今の時間おしえて",
    "何時になってる", "時間だけ知りたい", "今って何時",
    "現在時刻は", "何時くらいだろう", "時刻を確認したい",
    "いま何時になったかな", "そういえば今何時",
)

FOREIGN_TIME_FORMS: Final[tuple[str, ...]] = (
    "{city}って今何時", "{city}の時間わかる", "{city}は今何時ごろ",
    "{city}の現地時間教えて", "向こう、{city}は今何時",
)

WEATHER_FORMS: Final[tuple[str, ...]] = (
    "{city}の天気は", "{city}どんな天気", "{city}の天気教えて", "{city}は今日晴れてる",
    "{city}の空模様どう", "{city}、雨降ってる", "{city}の天候わかる",
    "{city}の天気どうなってる", "{city}って今日暑い",
)

REMEMBER_FORMS: Final[tuple[str, ...]] = (
    "{fact}って覚えといて", "{fact}。忘れないで", "{fact}ってメモして",
    "{fact}、記録しておいて", "{fact}っていうのを覚えて", "{fact}を頭に入れといて",
    "覚えておいてほしい。{fact}", "{fact}ってことね、控えといて",
)

#: 想起の言い回し。**必ず「私が前に伝えた」という手がかりを含める。**
#:
#: 実測(jarvis-v3、66/70 → 62/70)で、この手がかりを欠いた
#: 「{subject}って何だっけ」「{subject}のこと覚えてる」「{subject}について教えて」を
#: 学習させた結果、`recall_fact` が「〜だっけ」全般に発火するようになった。
#:
#:   g021 去年のノーベル平和賞って誰だっけ  web_search -> recall_fact(誤)
#:   g062 さっき話したあの件、覚えてる?     なし       -> recall_fact(誤)
#:   g063 今日の余生、何か入ってたっけ       なし       -> recall_fact(誤)
#:
#: 「だっけ」は一般知識を尋ねるときの言い方でもある。
#: 記憶の想起と一般質問を分けるのは主題ではなく**出所**なので、
#: 出所を示す語(前に言った・メモした・登録した)を必ず入れる。
RECALL_FORMS: Final[tuple[str, ...]] = (
    "前に言った{subject}のこと、覚えてる",
    "{subject}についてメモしてもらったやつ教えて",
    "{subject}の話、前に伝えたよね。なんだった",
    "私が登録した{subject}の情報を出して",
    "{subject}について前に話したこと思い出させて",
    "{subject}、前に教えたと思うんだけど何だっけ",
    "覚えててもらった{subject}の件、確認したい",
    "{subject}のことメモしてたよね",
)

#: 想起に見えて想起ではない発話。**対比のために入れる。**
#:
#: 表層の手がかり(だっけ・覚えてる)は同じで、正解が違うものを並べる。
#: これが無いと、モデルは手がかりだけを覚えて出所を見なくなる。
#: (user, 期待する道具, 引数, 観測, 応答)
RECALL_CONTRAST: Final[tuple[tuple[str, str, dict, str, str], ...]] = (
    ("去年の国際大会の優勝国ってどこだっけ", "web_search",
     {"query": "国際大会 優勝国 昨年"}, "検索結果: 昨年はスペインが優勝。", "昨年はスペインが優勝しています。"),
    ("今年の芥川賞って誰だっけ", "web_search",
     {"query": "芥川賞 受賞者 今年"}, "検索結果: 受賞は2名。", "今年は2名が受賞しています。"),
    ("先週の為替ってどのくらいだっけ", "web_search",
     {"query": "ドル円 相場 先週"}, "検索結果: 1ドル150円前後。", "1ドル150円前後でした。"),
    ("次の連休っていつだっけ", "web_search",
     {"query": "次の連休 日程"}, "検索結果: 来月の中旬。", "来月の中旬です。"),
    ("最近話題のあの本の著者って誰だっけ", "web_search",
     {"query": "話題の書籍 著者"}, "検索結果: 著者は田村氏。", "田村さんという方です。"),
)

#: 一般常識なので、道具を使わず直答すべきもの。
#: 「だっけ」の形だが検索も想起も要らない層(docs/knowledge-and-search.md の二層方針)。
#:
#: **表層の類似度ゲートでは捕まらない汚染に注意すること。**
#: 最初ここに「水の沸点って何度だっけ」を入れていたが、
#: golden g016「水って何度で沸騰するんだった?」と**同じ事実・同じ答え**だった。
#: 類似度は 0.57 でゲートを通ってしまう。言い回しが違っても中身が同じなら汚染。
#: 一方「去年の国際大会の優勝国」と g021「去年のノーベル平和賞」は
#: 同じ型だが別の事実なので、**規則を教えているだけで汚染ではない**。
DIRECT_ANSWER_CASES: Final[tuple[tuple[str, str], ...]] = (
    ("1年って何日だっけ", "365日です。うるう年は366日です。"),
    ("1キロって何グラムだっけ", "1000グラムです。"),
    ("三角形の内角の和って何度だっけ", "180度です。"),
    ("1時間って何分だっけ", "60分です。"),
    ("光の速さってどのくらいだっけ", "秒速およそ30万キロメートルです。"),
    ("1ダースって何個だっけ", "12個です。"),
    ("日本の都道府県っていくつだっけ", "47です。"),
    ("1マイルって何キロだっけ", "およそ1.6キロメートルです。"),
    ("一週間って何時間だっけ", "168時間です。"),
    ("虹って何色だっけ", "日本では7色とされています。"),

    # --- 歴史 ---
    # g015(織田信長を討ったのは誰か)で base も v2 も誤答した。
    # 4B は歴史上の人物関係を誤って覚えており、しかも間違いに気づかない。
    # 検索に倒すのは g015 の期待(道具なし + 必須語)と矛盾するので、
    # 同じ層の別の事実を直答で教えて矯正を狙う。
    ("鎌倉幕府を開いたのって誰だっけ", "源頼朝です。"),
    ("江戸幕府の初代将軍って誰だったっけ", "徳川家康です。"),
    ("関ヶ原の戦いって何年だっけ", "1600年です。"),
    ("大化の改新を進めたのって誰だっけ", "中大兄皇子と中臣鎌足です。"),
    ("豊臣秀吉って何をした人だっけ", "織田信長の後を継いで天下を統一した武将です。"),
    ("明治維新って何年ごろだっけ", "1868年ごろです。"),
    ("聖徳太子が定めたものって何だっけ", "十七条憲法と冠位十二階です。"),

    # --- 理科 ---
    ("水の分子って何でできてるんだっけ", "水素2つと酸素1つです。"),
    ("重力加速度っていくつだっけ", "およそ秒速毎秒9.8メートルです。"),
    ("酸素の元素記号って何だっけ", "Oです。"),
    ("人体の骨の数って何本だっけ", "成人でおよそ206本です。"),
    ("音の速さってどのくらいだっけ", "空気中でおよそ秒速340メートルです。"),
    ("地球から月までってどのくらいだっけ", "およそ38万キロメートルです。"),

    # --- 地理 ---
    ("日本で一番長い川ってどこだっけ", "信濃川です。"),
    ("日本で一番大きい湖ってどこだっけ", "琵琶湖です。"),
    ("世界で一番高い山ってどこだっけ", "エベレストです。"),
    ("日本の人口っておよそどのくらいだっけ", "およそ1億2千万人です。"),

    # --- 算数 ---
    ("円周率っていくつだっけ", "およそ3.14です。"),
    ("正十二角形の内角の和って何度だっけ", "1800度です。"),
)

#: 道具に見えて道具ではない発話。これを入れないと発火率だけ上がって
#: 誤起動に倒れる(B0 実測で、雑談に set_timer が発火した)。
NO_TOOL_CASES: Final[tuple[tuple[str, str], ...]] = (
    ("時間が経つのは早いね", "本当にあっという間ですね。"),
    ("最近やたら天気の話ばかりしてる気がする", "季節の変わり目はどうしても増えますね。"),
    ("タイマーって便利だよね", "手が離せないときには特に助かりますね。"),
    ("この時計、父からもらったんだ", "長く使われているものは良いですね。"),
    ("覚えるのが苦手でさ", "書き留めておくと楽になりますよ。"),
    ("検索ばっかりしてると疲れる", "たまには画面から離れるのも良いかもしれません。"),
    ("天気予報っていつも外れる", "先の予報ほど難しいようですね。"),
    ("昔は時間にうるさかったんだよ", "今はゆとりが持てているのですね。"),
    ("思い出すって不思議だよね", "きっかけひとつで戻ってきますね。"),
    ("ここから駅まで何分くらいだと思う", "歩いて10分ほどではないでしょうか。"),
    ("タイマー止めといたよ", "承知しました。ありがとうございます。"),
    ("そういえば天気の話じゃないんだけどさ", "はい、どうぞ。"),
    ("調べ物ばかりの一日だった", "お疲れさまでした。"),
    ("天気予報士って大変な仕事だよね", "外れたときに矢面に立ちますからね。"),
    ("記憶力ってどうやったら伸びるんだろう", "使う場面を増やすのが近道だと言われますね。"),
    ("時計の針の音って落ち着く", "静かな部屋だと余計にそう感じますね。"),
    ("さっきのタイマー、助かったよ", "お役に立てて何よりです。"),
    ("天気次第で予定を決めるの、やめたい", "決めてしまったほうが楽なこともありますね。"),
    ("今日は何もしたくない気分", "そういう日もありますよ。"),
    ("検索しても出てこないことってあるよね", "情報になっていないことは多いですね。"),
    ("覚えててくれてありがとう", "とんでもないことです。"),
    ("時間ができたら旅行に行きたい", "どちらへ行かれたいのですか。"),
    ("パスタって何分茹でるのが正解なんだろう", "袋の表示より1分短めが好まれるようです。"),
    ("天気の話しかしてない気がしてきた", "では別の話にしましょうか。"),
    ("あのタイマーの音、大きすぎない", "音量は下げられますよ。"),
    ("何時に寝るのが体にいいんだろう", "同じ時刻に寝るのが一番だと言われますね。"),
    ("思い出せそうで思い出せない", "きっかけがあれば戻ってくるかもしれません。"),
    ("最近ニュース見てないな", "たまには離れるのも良いですよ。"),
    ("君は天気が好きなの", "話題として面白いとは思います。"),
    ("時間の使い方が下手でさ", "何から手をつけるか決めるだけでも変わりますよ。"),
)


def _tool_turn(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def _sample(
    category: str,
    user: str,
    name: str,
    arguments: dict[str, Any],
    observation: str,
    reply: str,
) -> dict[str, Any]:
    return {
        "category": category,
        "messages": [
            {"role": "user", "content": user},
            _tool_turn(name, arguments),
            {"role": "tool", "tool_name": name, "content": observation},
            {"role": "assistant", "content": reply},
        ],
    }


# --------------------------------------------------------------------------
# 意図ごとの生成器。すべて (rng) -> sample。
# --------------------------------------------------------------------------

def _make_timer(rng: random.Random) -> dict[str, Any]:
    item, natural = rng.choice(COOKING)
    form = rng.choice(TIMER_FORMS)
    # 調理の言い回しには、その調理に自然な分数を入れる。
    # 「パスタ茹でるから90分」のような、意味の通らない例を学ばせない。
    minutes = natural if "{item}" in form else rng.choice(
        [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 45, 60, 90]
    )
    user = form.format(n=minutes, item=item)
    reply = rng.choice([
        f"{minutes}分で計り始めます。",
        f"{minutes}分ですね。始めました。",
        f"承知しました。{minutes}分後にお知らせします。",
        f"{minutes}分のタイマーを動かしています。",
    ])
    return _sample(
        "tool", user, "set_timer", {"duration_minutes": minutes},
        f"{minutes}分のタイマーを開始しました", reply,
    )


def _make_time(rng: random.Random) -> dict[str, Any]:
    hour = rng.randint(6, 23)
    minute = rng.choice([0, 5, 12, 20, 25, 33, 41, 48, 55])
    user = rng.choice(TIME_FORMS)
    reply = rng.choice([
        f"{hour}時{minute}分です。",
        f"ただいま{hour}時{minute}分でございます。",
        f"{hour}時{minute}分になりました。",
    ])
    return _sample(
        "tool", user, "get_current_time", {},
        f"2026年8月24日 月曜日 {hour}時{minute}分", reply,
    )


def _make_foreign_time(rng: random.Random) -> dict[str, Any]:
    city = rng.choice(FOREIGN_CITIES)
    hour = rng.randint(0, 23)
    minute = rng.choice([5, 15, 30, 45])
    user = rng.choice(FOREIGN_TIME_FORMS).format(city=city)
    reply = rng.choice([
        f"{city}は{hour}時{minute}分です。",
        f"現地は{hour}時{minute}分ですね。",
    ])
    return _sample(
        "tool", user, "get_current_time", {"timezone": TIMEZONES[city]},
        f"{city} 2026年8月24日 {hour}時{minute}分", reply,
    )


def _make_weather(rng: random.Random) -> dict[str, Any]:
    city = rng.choice(CITIES)
    sky = rng.choice(["晴れ", "曇り", "雨", "晴れのち曇り", "にわか雨"])
    high = rng.randint(8, 36)
    user = rng.choice(WEATHER_FORMS).format(city=city)
    reply = rng.choice([
        f"{city}は{sky}、最高{high}度の見込みです。",
        f"{sky}で、最高気温は{high}度だそうです。",
        f"{city}の今日は{sky}です。最高{high}度まで上がります。",
    ])
    return _sample(
        "tool", user, "get_weather", {"location": city},
        f"{city} 本日 {sky} 最高{high}度 最低{high - rng.randint(4, 7)}度", reply,
    )


def _make_weather_here(rng: random.Random) -> dict[str, Any]:
    """場所を言われなかったら location を埋めない。

    地名を推測して埋めるのは、ユーザーが言っていないことを勝手に決める行為。
    引数を省く例を入れておかないと、モデルはそれらしい地名を捏造する。
    """
    sky = rng.choice(["晴れ", "曇り", "雨", "雪"])
    high = rng.randint(2, 34)
    user = rng.choice([
        "今日の天気は", "外の天気どう", "天気教えて", "今日って傘要る",
        "こっちの天気わかる", "天気どんな感じ", "今日は寒くなる",
        "外どうなってる", "洗濯物干して平気かな", "今日の予報は",
        "傘持っていったほうがいい", "上着いるかな",
        "天気の様子を知りたい", "今日は晴れる", "夕方までもつかな",
        "外の様子どう", "今日の気温どのくらい",
    ])
    reply = rng.choice([
        f"{sky}で、最高{high}度の予報です。",
        f"今日は{sky}です。最高気温は{high}度だそうです。",
    ])
    return _sample(
        "tool", user, "get_weather", {},
        f"本日 {sky} 最高{high}度", reply,
    )


def _make_remember(rng: random.Random) -> dict[str, Any]:
    fact, subject = rng.choice(FACTS)
    user = rng.choice(REMEMBER_FORMS).format(fact=fact)
    reply = rng.choice([
        "覚えました。",
        "承知しました。控えておきます。",
        "記録しました。",
        "はい、覚えておきます。",
    ])
    return _sample(
        "tool", user, "remember_fact", {"fact": fact, "subject": subject},
        "記憶しました", reply,
    )


def _make_recall(rng: random.Random) -> dict[str, Any]:
    fact, subject = rng.choice(FACTS)
    user = rng.choice(RECALL_FORMS).format(subject=subject)
    reply = rng.choice([
        f"{fact}と伺っています。",
        f"{fact}、と記録しています。",
        f"{fact}ですね。",
    ])
    return _sample("tool", user, "recall_fact", {"query": subject}, fact, reply)


def _make_recall_contrast(rng: random.Random) -> dict[str, Any]:
    """「だっけ」だが想起ではなく検索が正解のもの。"""
    user, tool, args, observation, reply = rng.choice(RECALL_CONTRAST)
    return _sample("tool", user, tool, args, observation, reply)


def _make_direct_answer(rng: random.Random) -> dict[str, Any]:
    """「だっけ」だが道具を使わず直答すべきもの。"""
    user, reply = rng.choice(DIRECT_ANSWER_CASES)
    return {
        "category": "tool_negative",
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": reply},
        ],
    }


def _make_search(rng: random.Random) -> dict[str, Any]:
    user, query, reply = rng.choice(SEARCH_TOPICS)
    return _sample(
        "tool", user, "web_search", {"query": query},
        f"検索結果(2026年8月24日時点): {reply}", reply,
    )


def _make_calculate(rng: random.Random) -> dict[str, Any]:
    """計算の依頼。**観測は道具に実際に作らせる。**

    道具の往復を教えるデータなので、観測が実出力と食い違っていたら
    嘘を教えることになる。実測で 1 件やらかしている:

        生成した観測: 「4050 * 0.75 は 3037 です」
        道具の実出力: 「4050 * 0.75 は 3037.5 です」(int で落としていた)

    金額を 20 の倍数に揃えているのは、扱う割合(10/15/20/25/30/40%)の
    どれでも整数になるため。小数が出ると読み上げが不自然になる。
    """
    from jarvis.tools import calculate

    template, expression, reply = rng.choice(CALC_CASES)
    price = rng.randrange(1200, 9900, 20)          # 20 の倍数
    people = rng.randint(3, 8)
    percent = rng.choice([10, 15, 20, 25, 30, 40])

    if "{people}" in template:
        price = price // people * people           # 割り切れる金額にする
        rate = ""
    elif "引き" in template:
        rate = f"{(100 - percent) / 100:.2f}"
    elif "消費税" in template:
        rate = f"{(100 + percent) / 100:.2f}"
    else:
        rate = f"{percent / 100:.2f}"

    user = template.format(price=price, people=people, percent=percent)
    formula = expression.format(price=price, people=people, rate=rate)
    observation = calculate(formula)

    # 道具の出力から答えを読み取る。生成側で計算し直すと再びずれる。
    match = re.search(r"は (-?[\d.]+) です$", observation)
    if match is None or "." in match.group(1):
        return {}                                   # 小数になったら捨てる
    return _sample(
        "tool", user, "calculate", {"expression": formula},
        observation, reply.format(answer=int(match.group(1))),
    )


def _make_cancel(rng: random.Random) -> dict[str, Any]:
    """タイマーの取り消し。用途を言わない言い方も混ぜる。"""
    label, _ = rng.choice(COOKING)
    form = rng.choice(CANCEL_FORMS)
    user = form.format(label=label)
    named = "{label}" in form
    # 引数名は `label`。`set_timer` と揃えてある(揃っていないとモデルが誤る、実測)。
    arguments = {"label": label} if named else {}
    observation = (f"{label}の10分のタイマーを取り消した" if named
                   else "10分のタイマーを取り消した")
    reply = rng.choice([
        f"{label}のタイマーを取り消しました。" if named else "タイマーを取り消しました。",
        "取り消しました。",
        "承知しました。止めました。",
    ])
    return _sample("tool", user, "cancel_timer", arguments, observation, reply)


def _make_calc_negative(rng: random.Random) -> dict[str, Any]:
    """数字を含むが計算の依頼ではない発話。

    これを入れないと `calculate` が数字を見るたびに発火する。
    """
    user, reply = rng.choice(CALC_NEGATIVE_CASES)
    return {
        "category": "tool_negative",
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": reply},
        ],
    }


def _make_no_tool(rng: random.Random) -> dict[str, Any]:
    user, reply = rng.choice(NO_TOOL_CASES)
    return {
        "category": "tool_negative",
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": reply},
        ],
    }


INTENTS: Final[dict[str, Callable[[random.Random], dict[str, Any]]]] = {
    "timer": _make_timer,
    "time": _make_time,
    "foreign_time": _make_foreign_time,
    "weather": _make_weather,
    "weather_here": _make_weather_here,
    "remember": _make_remember,
    "recall": _make_recall,
    "search": _make_search,
    "calculate": _make_calculate,
    "cancel": _make_cancel,
    "recall_contrast": _make_recall_contrast,
    "direct_answer": _make_direct_answer,
    "calc_negative": _make_calc_negative,
    "no_tool": _make_no_tool,
}

#: 道具を呼ばない例を作る意図。比率の計算に使う。
NEGATIVE_INTENTS: Final[frozenset[str]] = frozenset(
    {"direct_answer", "calc_negative", "no_tool"}
)

#: 負例を正例の何倍作るか。
#:
#: **どちらか一方に寄せると必ず壊れる**ことが実測で分かっている。
#:   v3/v4 正例を厚くした   → 過剰発火(golden 66→62)
#:   v5/v6 負例だけにした   → **道具を呼ばなくなった**
#:                            (v6 は calculate も web_search も呼ばない)
#: 意図の数は正例 8 に対し負例 3 なので、件数を揃えるには負例側を厚くする。
NEGATIVE_RATIO: Final[float] = 2.5


def _user_text(sample: dict[str, Any]) -> str:
    return sample["messages"][0]["content"]


def _final_reply(sample: dict[str, Any]) -> str:
    return sample["messages"][-1]["content"]


def generate(
    golden: list[str],
    per_intent: int = DEFAULT_PER_INTENT,
    seed: int = 20260824,
    only: tuple[str, ...] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """意図ごとに per_intent 件まで作る。汚染と重複は捨てる。

    Args:
        golden: 評価セットの発話。これに似たものは学習に入れない。
        per_intent: 1 意図あたりの上限。
        seed: 乱数の種。同じ種なら同じデータが出る。

    Returns:
        (採用したサンプル, 意図ごとの採用数と除外理由ごとの件数)
    """
    rng = random.Random(seed)
    accepted: list[dict[str, Any]] = []
    seen: list[str] = []
    stats: dict[str, int] = {}

    def bump(key: str) -> None:
        stats[key] = stats.get(key, 0) + 1

    for name, make in INTENTS.items():
        # 意図を選べるようにしているのは、**何が効いたのかを切り分けるため**。
        # jarvis-v4 で g015(織田信長 → 光秀)が直ったが、道具の正例と
        # 負例を同時に足したので、どちらが効いたのか分からなかった。
        if only is not None and name not in only:
            continue
        # 負例は正例より厚く作る(NEGATIVE_RATIO の説明を参照)。
        want = round(per_intent * NEGATIVE_RATIO) if name in NEGATIVE_INTENTS else per_intent
        made = 0
        # 言い回し×値の組み合わせが尽きることがあるので試行回数で打ち切る。
        # 尽きたまま回し続けると重複除外だけが増えて止まらない。
        for _ in range(want * 40):
            if made >= want:
                break
            sample = make(rng)
            if not sample:
                # 生成器が「この組み合わせは使えない」と判断した回。
                bump("除外・生成器が棄却")
                continue
            user = _user_text(sample)

            issues = quality_issues(user, _final_reply(sample))
            if issues:
                bump(f"除外・品質({issues[0]})")
                continue
            if any(_similar(user, g) >= TEMPLATE_SIMILARITY_LIMIT for g in golden):
                bump("除外・評価セットに類似")
                continue
            if any(_similar(user, s) >= NEAR_DUPLICATE_LIMIT for s in seen):
                bump("除外・生成物どうしが重複")
                continue

            sample["intent"] = name
            accepted.append(sample)
            seen.append(user)
            made += 1
        stats[f"採用・{name}"] = made

    return accepted, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(REPO / "train" / "data" / "tools_v1.jsonl"))
    parser.add_argument("--golden", default=str(REPO / "eval" / "golden_set.jsonl"))
    parser.add_argument("--per-intent", type=int, default=DEFAULT_PER_INTENT)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--dry-run", action="store_true", help="書き出さずに件数だけ出す")
    parser.add_argument(
        "--only", nargs="+", default=None,
        help=f"この意図だけ作る。選べるのは: {' '.join(INTENTS)}",
    )
    args = parser.parse_args(argv)

    # golden set を読めないなら生成しない。汚染検査の無いデータは
    # 学習後の数字を丸ごと無意味にする(generate_data.py と同じ規律)。
    try:
        golden = load_golden_utterances(pathlib.Path(args.golden))
    except (OSError, ValueError) as exc:
        print(f"golden set を読めないので生成しない: {exc}", file=sys.stderr)
        return 2
    if len(golden) < 70:
        print(f"golden set が少なすぎる({len(golden)}件)。汚染検査が効かない", file=sys.stderr)
        return 2

    if args.only:
        unknown = set(args.only) - set(INTENTS)
        if unknown:
            print(f"知らない意図: {sorted(unknown)}", file=sys.stderr)
            return 2

    samples, stats = generate(
        golden, per_intent=args.per_intent, seed=args.seed,
        only=tuple(args.only) if args.only else None,
    )

    print(f"golden {len(golden)}件と照合 / 採用 {len(samples)}件")
    for key in sorted(k for k in stats if k.startswith("採用")):
        print(f"  {key:<22} {stats[key]}")
    for key in sorted(k for k in stats if k.startswith("除外")):
        print(f"  {key:<22} {stats[key]}")

    if args.dry_run:
        return 0

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for sample in samples:
            fh.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"書き出した: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
