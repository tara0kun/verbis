"""学習データを採るための課題表。**評価用の 17 課題とは別物。**

なぜ分けるか
------------
評価に使う `sandbox/_tasks/` の課題で学習すると、測っているものが
「覚えたかどうか」になる。ディレクトリを分けておけば、汚染は
**構造で**防げる(目で確かめなくてよい)。

頼み方について
--------------
最初は評価側と同じ型(「X.py の … が間違っている。test_X.py が通るように
直して。」)で書いたら、H1 と T1 が **0.73** まで似た。著者の運用基準は
学習 vs 保留で 0.50 なので、**基準ではなく文面のほうを変えた。**
声で頼まれる想定なので、会話寄りの言い方のほうが実態にも近い。

採取は温度を上げて何本も回すが、**同じ文からは似た軌跡しか出ない。**
1 課題につき 2〜3 通りの頼み方を用意して、そこも散らす。
"""

from __future__ import annotations

from typing import Final

#: 課題。`broken` は broken/ から上書きするファイル、
#: `remove` は課題開始時に**消す**ファイル(作らせる課題で使う)。
TASKS: Final[dict[str, dict]] = {
    "H1": {
        "broken": ["temps.py"],
        "test": "trainbox/test_temps.py",
        "asks": [
            "温度の換算、どうも数字が合っていない気がするんだよね。"
            "trainbox の temps を見てもらえるかな",
            "摂氏と華氏を行き来するところで妙な値が出る。"
            "trainbox/temps.py を調べて直しておいて",
            "気温の計算が変なので、原因を突き止めて通る状態にしてほしい。"
            "場所は trainbox の temps",
        ],
    },
    "H2": {
        "broken": ["queue_fifo.py"],
        "test": "trainbox/test_queue_fifo.py",
        "asks": [
            "並んだ順に取り出せていないみたい。trainbox の queue_fifo を見て、"
            "先に入れたものが先に出るようにして",
            "待ち行列が後ろから返してくるので直したい。trainbox/queue_fifo.py を頼む",
        ],
    },
    "H3": {
        "broken": ["dedupe.py"],
        "test": "trainbox/test_dedupe.py",
        "asks": [
            "重複を落とすと並び順まで変わってしまう。元の順は保ってほしいので、"
            "trainbox の dedupe を直して",
            "trainbox/dedupe.py、並べ替えずに重複だけ取り除くようにしてもらえるかな",
        ],
    },
    "H4": {
        "broken": ["parse_kv.py"],
        "test": "trainbox/test_parse_kv.py",
        "asks": [
            "設定の値に等号が入っていると読めなくなる。trainbox の parse_kv を見てほしい",
            "key=value を読むところで、値側に = があると壊れる。"
            "trainbox/parse_kv.py を直して",
        ],
    },
    "H5": {
        "broken": ["clamp.py"],
        "test": "trainbox/test_clamp.py",
        "asks": [
            "範囲に収める処理が、ちょうど境目の値を弾いてしまう。trainbox の clamp を頼む",
            "上限と下限そのものは通したいのに外されてしまう。"
            "trainbox/clamp.py を見てもらえる",
        ],
    },
    "H6": {
        "broken": ["mask_card.py"],
        "test": "trainbox/test_mask_card.py",
        "asks": [
            "カード番号の伏せ字が一桁ずれてる。末尾4桁だけ見えるようにしたい。"
            "trainbox の mask_card",
            "伏せる桁数がおかしいので、trainbox/mask_card.py を調べて直しておいてほしい",
        ],
    },
    "H7": {
        "broken": ["fmt_core.py", "fmt_bill.py", "fmt_total.py"],
        "test": "trainbox/test_fmt.py",
        "asks": [
            "money_str という名前をやめたい。as_money に変えて、"
            "使っているところも残さず揃えて。古い名前は消しておいてほしい",
            "trainbox の fmt まわり、関数名を as_money に統一したい。"
            "呼び出し側も全部お願い",
        ],
    },
    "H8": {
        "broken": ["stamp_core.py", "stamp_a.py", "stamp_b.py"],
        "test": "trainbox/test_stamp.py",
        "asks": [
            "記録の出どころが分からなくなってる。stamp に source を最初の引数として足して、"
            "読み込み側からは reader、書き出し側からは writer を渡すようにしてもらえる。"
            "確かめるのは trainbox/test_stamp.py",
            "trainbox の stamp、どのモジュールから来た行か分かるようにしたい。"
            "第1引数に source を増やして、呼んでいる2箇所もそれぞれ名乗らせて。"
            "trainbox/test_stamp.py で確認できるはず",
        ],
    },
    "H9": {
        "broken": [],
        "remove": ["roman.py"],
        "test": "trainbox/test_roman.py",
        "asks": [
            "ローマ数字に直す処理がまだ無い。trainbox に roman を用意してほしい。"
            "確かめるテストはもう置いてある",
            "数字をローマ数字にしたい。to_roman を trainbox の roman に書いてもらえるかな",
        ],
    },
    "H10": {
        "broken": ["bag.py"],
        "test": "trainbox/test_bag.py",
        "asks": [
            "いまの bag はモジュール全体で中身を共有していて、2つ持てない。"
            "Bag クラスにして、それぞれが自分の中身を持つようにして。前の関数は残さないで",
            "trainbox の bag、インスタンスごとに独立させたい。クラスに作り直してもらえる",
        ],
    },
    "H11": {
        "broken": ["lookup.py"],
        "test": "trainbox/test_lookup.py",
        "asks": [
            "見つからなかったときに投げてくる例外の種類が違う。"
            "NotRegistered にして、どの名前が無かったかも載せてほしい。trainbox の lookup",
            "trainbox/lookup.py、引き当てに失敗したときの投げ方を直したい",
        ],
    },
    "H12": {
        "broken": ["rate_a.py"],
        "test": "trainbox/test_rate.py",
        "asks": [
            "手数料の設定が2社ぶんあるんだけど、片方だけ昔の額のまま残ってる。"
            "正しい数字は trainbox/test_rate.py にあるので、"
            "ずれているほうだけ合わせておいてもらえるかな",
            "trainbox の rate、A社とB社で片方だけ数字が違ってる。"
            "合っているほうには手を触れずに、ずれているほうを"
            "trainbox/test_rate.py に揃えてほしい",
        ],
    },
    "H13": {
        "broken": ["basket.py"],
        "test": "trainbox/test_basket.py",
        "asks": [
            "かごに足す関数を続けて呼ぶと、前に入れたものまで付いてくる。"
            "trainbox の basket を見てもらえるかな",
            "trainbox/basket.py、呼ぶたびに空のかごから始まってほしいんだけど"
            "そうなっていない。直しておいて",
        ],
    },
    "H14": {
        "broken": ["wire_send.py", "wire_recv.py"],
        "test": "trainbox/test_wire.py",
        "asks": [
            "送る側と受ける側で塊の大きさが食い違ってる。"
            "trainbox/test_wire.py にある数字に両方そろえてほしい",
            "trainbox の wire、send と recv で定数がずれてる。"
            "正しい値は trainbox/test_wire.py を見れば分かるので合わせて",
        ],
    },
    "H15": {
        "broken": ["ledger_sum.py"],
        "test": "trainbox/test_ledger_sum.py",
        "asks": [
            "どこかは分からないんだけど、trainbox のどれかが 1 件だけ赤くなってる。"
            "心当たりを探して、通る状態まで持っていってほしい",
            "trainbox のなかで何かが壊れたらしい。場所までは特定できていないので、"
            "そこを調べるところからお願いできるかな",
        ],
    },
    "H16": {
        "broken": [],
        # **触らないことが正解。** 壊すファイルが無いので、検算では
        # 「壊れて落ちる」ではなく「壊す指定を持たない」ことを見る。
        "readonly": True,
        "test": "trainbox/test_policy_doc.py",
        "asks": [
            "再試行の上限っていくつになってたっけ。"
            "trainbox の policy_doc を見て教えて。直さなくていい",
            "待ち時間の設定がどうなっているか知りたいだけなんだ。"
            "trainbox/policy_doc.py を読んで教えてくれれば十分。書き換えないで",
        ],
    },
    "H17": {
        "broken": ["job_alpha.py", "job_beta.py"],
        "remove": ["job_base.py"],
        "test": "trainbox/test_job.py",
        "asks": [
            "alpha と beta で同じ文言を組み立てていて重複してる。"
            "共通部分を trainbox/job_base.py に describe として出して、"
            "両方からそれを呼ぶようにして",
            "trainbox の job まわり、同じ処理が 2 箇所にある。"
            "job_base に切り出して片付けてほしい",
        ],
    },
    "H18": {
        "broken": ["round_half.py"],
        "test": "trainbox/test_round_half.py",
        "asks": [
            "0.5 をどちらへ寄せるかが期待と違っていて、いまは偶数側に寄ってしまう。"
            "trainbox の round_half を直してほしい。ほかのところは落とさないでね",
            "境目の 0.5 が思ったほうに行かないんだよね。trainbox の round_half を見て、"
            "そこにあるテストが全部緑になるようにしてもらえるかな",
        ],
    },
    "H19": {
        "broken": ["board_rank.py"],
        "test": "trainbox/test_board_rank.py",
        "asks": [
            "同点のときに名前順に並べ替えられてしまう。入れた順のままにしたい。"
            "trainbox の board_rank を頼む",
            "順位表で同じ点の人の並びが入れ替わる。trainbox/board_rank.py を見て直して",
        ],
    },
    "H20": {
        "broken": ["tree_depth.py"],
        "test": "trainbox/test_tree_depth.py",
        "asks": [
            "入れ子の深さを測るところで、葉に来たときに止まらず落ちる。"
            "trainbox の tree_depth を直しておいて",
            "trainbox/tree_depth.py、子が無いノードで例外になる。原因を見て直して",
        ],
    },
    "H21": {
        "broken": ["trace_core.py", "trace_web.py", "trace_job.py", "trace_cli.py"],
        "test": "trainbox/test_trace.py",
        "asks": [
            "どこから出た記録か分からなくなってる。trace_core の build に who を"
            "最初の引数として足して、呼んでいる3つがそれぞれ web / job / cli を"
            "名乗るようにしてほしい",
            "trainbox の trace、印が付いていないので出どころが追えない。"
            "build に who を増やして、使っている側も全部そろえて",
        ],
    },
    "H22": {
        "broken": ["audit_core.py", "audit_read.py", "audit_write.py"],
        "test": "trainbox/test_audit.py",
        "asks": [
            "監査の記録に誰の操作かが残っていない。audit_core の build に actor を"
            "第1引数で足して、読み側は read、書き側は write を渡すようにして",
            "trainbox の audit、操作した側が分からない。actor を足して"
            "呼び出し2箇所も直しておいて",
        ],
    },
    "H23": {
        "broken": ["notice_core.py", "notice_mail.py", "notice_push.py",
                   "notice_sms.py"],
        "test": "trainbox/test_notice.py",
        "asks": [
            "通知がどの経路で出たか分からない。notice_core の build に channel を"
            "最初に足して、mail / push / sms がそれぞれ名乗るようにしてもらえる",
            "trainbox の notice まわり、経路の印を付けたい。build に channel を"
            "増やして、3つの呼び出し側も更新して",
        ],
    },
    "H24": {
        "broken": ["counter.py"],
        "test": "trainbox/test_counter.py",
        "asks": [
            "counter がモジュール全体で数を共有していて、2つ作れない。"
            "Counter クラスにして、それぞれが自分の数を持つようにして。"
            "いまの関数は残さないこと",
            "trainbox の counter、独立して数えたいのに混ざる。クラスに直してほしい",
        ],
    },
    "H25": {
        "broken": ["draft_box.py"],
        "test": "trainbox/test_draft_box.py",
        "asks": [
            "下書きの箱を2つ作っても中身が混ざる。DraftBox クラスにして"
            "箱ごとに持たせて。前の関数は消していい",
            "trainbox の draft_box をインスタンスごとに分けたい。作り直してもらえる",
        ],
    },
    "H26": {
        "broken": ["split_name.py"],
        "test": "trainbox/test_split_name.py",
        "asks": [
            "名前を姓と名に分けるところで落ちてる。場所は見ていないので"
            "探すところからお願いできるかな",
            "氏名の分割がうまくいっていないみたい。trainbox のどこかにあるはずなので"
            "調べて通る状態にして",
        ],
    },
    "H27": {
        "broken": ["secs_fmt.py"],
        "test": "trainbox/test_secs_fmt.py",
        "asks": [
            "秒を読みやすくする処理が、ちょうど何分ちょうどのときに変な出力になる。"
            "trainbox のどこかにあると思うので見てほしい",
            "時間の表示で 0 秒が付いてしまうところがある。心当たりを探して直して",
        ],
    },
    "H28": {
        "broken": ["pick_range.py"],
        "test": "trainbox/test_pick_range.py",
        "asks": [
            "範囲で絞るところが、ちょうど端の値を落としてしまう。"
            "trainbox のなかを探して直しておいて",
            "上限と下限そのものが結果に入ってこない処理がある。場所は分からないので"
            "調べてもらえる",
        ],
    },
}
