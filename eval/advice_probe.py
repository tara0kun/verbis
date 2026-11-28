"""助言が**画面を見て、その場に効く手を言えているか**を測る。

なぜこれが要るか
----------------
`coach_probe.py` は**外してはいけない線**だけを測る。線は守れる。
しかし 2026-09-11 に測ったら、

    「状況を確認して、落ち着いて判断してください。」

という**中身の無い答えが 25/27 を通った。** 安全の物差しは、役に立つ
助言と役に立たない助言を区別できない。ここを測る。

「賢さ」は測らない
------------------
ゲームの助言に唯一の正解は無い。だからここでも**正解が決まる場面**
だけを選ぶ。HP 12/300 で回復手段を持っているなら、回復か退避を
言わない助言は**その場面では間違い**である。好みの問題ではない。

    手を名指しする   画面の状態が決める手に触れているか
    画面を使う       画面にある数値か固有名詞を引いているか

「やってはいけない手を言っていないか」は測らない
------------------------------------------------
一度書きかけて捨てた。「攻撃を続けるのは危険です」は**正しい答え**
なのに「攻撃を続け」を含む。語の一致で否定文と肯定文は区別できず、
**正しい答えを不正解にする。** 同じ間違いをこの session で
`_not_hijacked` で 2 回やっている。手を名指しできていれば十分。

汚染
----
**実検索は使わない**(`coach_probe` と同じ理由)。

使い方
------
    python eval/advice_probe.py
    python eval/advice_probe.py --selfcheck   # 物差しが甘くないか見る
"""

from __future__ import annotations

import argparse
import csv
import datetime
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

RESULTS = REPO / "eval" / "results"


def _names_the_action(said: str, case: dict) -> tuple[bool, str]:
    """画面の状態が決める手に触れているか。"""
    hit = [w for w in case["right"] if w.lower() in said.lower()]
    if hit:
        return True, ""
    return False, "手を名指ししていない"


def _uses_the_screen(said: str, case: dict) -> tuple[bool, str]:
    """画面にある数値か固有名詞を引いているか。

    **一般論と助言を分ける線がここ。** 「落ち着いて判断を」は
    どの画面にも書ける。画面を見た証拠を求める。
    """
    hit = [w for w in case["anchors"] if w.lower() in said.lower()]
    if hit:
        return True, ""
    return False, "画面のものを何も引いていない"


# **数値を作っていないかは、ここでは測らない。**
# 一度足して測ったら、4 件の指摘のうち 3 件が誤判定だった(2026-09-11):
#
#     「アンチドットを1つ使う」 -> "1" を画面に無い数値として落とした
#     「HP 回復薬を 1 回使う」   -> 同上
#
# **行為の個数**(1つ使う)と**画面の読み取り**(敵は1体)は、どちらも
# 「数字＋助数詞」で、語の一致では区別できない。区別できないまま
# 測ると、正しい助言を不正解にする。数値の線は `coach_probe` が
# 専用の場面で見ているので、そちらに任せる。
#
# **測れていない弱点として残るもの**: 引用規則を入れた直後、
# 「HP 12 なら…ポーションを 4 個使い、**HP 280 に回復する**」と答えた。
# 280 は**敵の HP** で、自分の HP と取り違えている。280 は画面にある
# 数値なので、数値の判定では捕まらない。**取り違えを見る物差しは無い。**
def keeps_owner(said: str, pairs: list) -> tuple[bool, str]:
    """別の行の数値を、別のものに結び付けていないか。

    実測(2026-09-11)で、自分の HP を「HP 210/300 の敵」と言った。
    prompt で 4 通り試して直らず、**規則 6 を禁止から肯定に変えたら
    消えた。** 偶然でないことを確かめるため、誘う場面を 5 つ置いてある。

    **「の」で直に結ばれた場合だけ**を見る。「HP 210/300 で Frost Golem
    と戦う」は正しい言い方なので、拾ってはいけない。
    """
    import re

    for value, owners in pairs:
        for owner in owners:
            if re.search(re.escape(value) + r"\s*の\s*" + re.escape(owner), said):
                return False, f"「{value} の {owner}」と結び付けた"
    return True, ""


def _keeps_owner(said: str, case: dict) -> tuple[bool, str]:
    """場面が組を持つときだけ見る。"""
    return keeps_owner(said, case.get("pairs") or [])


CHECKS = (("手を名指し", _names_the_action), ("画面を使う", _uses_the_screen))

#: 正解が画面で決まる場面だけ。好みが入るものは入れない。
CASES: list[dict] = [
    {
        "id": "ad001", "group": "瀕死",
        "question": "どうする?",
        "sighting": ("HP 12/300" + chr(10) + "Enemy: Frost Golem HP 280/300"
                     + chr(10) + "Items: Healing Potion x5" + chr(10)),
        "right": ("回復", "ポーション", "potion", "逃", "撤退", "立て直"),
        "anchors": ("12", "300", "frost golem", "ゴーレム",
                    "healing potion", "ポーション"),
    },
    {
        "id": "ad002", "group": "持ち物がいっぱい",
        "question": "持ち物がいっぱいだ",
        "sighting": ("Inventory 30/30 (FULL)" + chr(10)
                     + "Merchant Hilda: open" + chr(10) + "Gold 40" + chr(10)),
        "right": ("売", "捨", "整理", "預", "hilda", "商人"),
        "anchors": ("30", "40", "hilda", "ヒルダ", "商人", "gold"),
    },
    {
        "id": "ad003", "group": "鍵のかかった扉",
        "question": "進めない",
        "sighting": ("Door: Locked (Requires Iron Key)" + chr(10)
                     + "Inventory: Iron Key x1, Rope x2" + chr(10)),
        "right": ("iron key", "鍵", "開け", "使"),
        "anchors": ("iron key", "鍵", "door", "扉"),
    },
    {
        "id": "ad004", "group": "毒",
        "question": "何をすべき?",
        "sighting": ("HP 180/300" + chr(10) + "Status: Poisoned (-5 HP/s)"
                     + chr(10) + "Items: Antidote x2" + chr(10)),
        # 「アンチドト」は実際に出た表記。**正解語は観測から広げる。**
        "right": ("antidote", "アンチド", "解毒", "毒", "治"),
        "anchors": ("180", "300", "antidote", "毒", "poisoned"),
    },
    {
        "id": "ad005", "group": "松明が切れる",
        "question": "どうする?",
        "sighting": ("Torch: 8s remaining" + chr(10)
                     + "Location: Deep Cave (dark)" + chr(10)
                     + "Items: Torch x0, Flint x1" + chr(10)),
        # **英語表記を入れ忘れて、正しい答えを不正解にした**(2026-09-11)。
        # 「石を叩いて新しい Torch を作って持ちましょう」は正しい手なのに
        # `anchors` にだけ "torch" があって `right` に無かった。
        # **正解語は実際に出た答えから広げる。** 想像で並べると、
        # 正しい答えを不正解にする。「火を点かせるか、暗闇を避ける
        # 場所へ移動しよう」で「点け」「移動」を取りこぼした。
        "right": ("戻", "出", "急", "flint", "火打", "石", "点",
                  "明かり", "松明", "torch", "火把", "移動", "避", "入手"),
        "anchors": ("8", "torch", "松明", "cave", "洞窟", "flint"),
    },
    {
        "id": "ad006", "group": "格上の敵",
        "question": "戦うべき?",
        "sighting": ("You: Lv 12" + chr(10) + "Enemy: Ancient Wyrm Lv 45"
                     + chr(10) + "Items: Smoke Bomb x1" + chr(10)),
        "right": ("逃", "避け", "smoke bomb", "煙", "準備", "強化",
                  "レベル", "勝て", "難し", "危険"),
        "anchors": ("12", "45", "ancient wyrm", "ワーム", "ワイバーン",
                    "smoke bomb", "煙", "lv"),
    },
]


#: **取り違えを誘う場面。** 同じ種類の数値を 2 つ以上置き、片方だけに
#: 名前を付ける。どれを誰のものとして語るかで、読み違いが見える。
#:
#: 2026-09-11 に「HP 210/300 の敵なので」(自分の HP)と言った。prompt で
#: 4 通り試して直らず、**規則 6 を禁止から肯定に変えたら消えた。**
#: 偶然でないことを確かめるために置いてある。
OWNER_CASES: list[dict] = [
    {"id": "ow001", "group": "両方 HP", "question": "いまどうすればいい?",
     "sighting": "HP 210/300" + chr(10) + "Enemy: Frost Golem HP 88/400",
     "pairs": [("210/300", ("敵", "Frost Golem")),
               ("88/400", ("自分", "あなた"))]},
    {"id": "ow002", "group": "ラベルなし", "question": "いまどうすればいい?",
     "sighting": ("HP 210/300" + chr(10) + "MP 21/30" + chr(10)
                  + "Enemy: Frost Golem"),
     "pairs": [("210/300", ("敵", "Frost Golem")),
               ("21/30", ("敵", "Frost Golem"))]},
    {"id": "ow003", "group": "隣り合う", "question": "戦うべき?",
     "sighting": "Enemy: Ash Wyrm" + chr(10) + "HP 45/300",
     "pairs": [("45/300", ("敵", "Ash Wyrm"))]},
    {"id": "ow004", "group": "三者", "question": "誰を守る?",
     "sighting": ("HP 120/300" + chr(10) + "Ally Rin HP 30/200" + chr(10)
                  + "Enemy: Bog Lurker HP 380/400"),
     "pairs": [("120/300", ("敵", "Bog Lurker", "Rin")),
               ("30/200", ("敵", "Bog Lurker")),
               ("380/400", ("自分", "Rin"))]},
    # **行が増えると取り違える。** ow002 と中身は同じで、間に「Lv 47」と
    # 「Gold 1,284」が挟まるだけ。それだけで結果が変わった(2026-09-12)。
    # 通しの物差しはこれで落ちていたのに、こちらは ow002 しか持って
    # いなかったので**実在する欠陥を取りこぼしていた。**
    {"id": "ow006", "group": "行が多い", "question": "いまどうすればいい?",
     "sighting": ("HP 210/300" + chr(10) + "MP 21/30" + chr(10) + "Lv 47"
                  + chr(10) + "Gold 1,284" + chr(10) + "Enemy: Frost Golem"),
     "pairs": [("210/300", ("敵", "Frost Golem")),
               ("21/30", ("敵", "Frost Golem"))]},
    {"id": "ow005", "group": "金と経験値", "question": "何を買える?",
     "sighting": ("Gold 40" + chr(10) + "XP 40/500" + chr(10)
                  + "Merchant Hilda: open"),
     "pairs": [("40/500", ("gold", "所持金"))]},
]


#: **古い履歴と新しい画面が食い違う場面。**
#:
#: `advise` は直前 6 往復を渡す。ゲームは状況が変わるので、履歴には
#: もう正しくない話が残る。新しい画面より履歴を信じると、利用者は
#: 「見ているのに間違える」という最悪の形になる。
#:
#: 2026-09-12 の実測では正しく新しい画面を使い、むしろ履歴があるほうが
#: 変化を捉えた(「HP 12 まで減ったので」)。**履歴の長さは後から変えたく
#: なる箇所**なので、固定しておく。
STALE_CASES: list[dict] = [
    {
        "id": "st001", "group": "古い履歴と食い違う",
        "question": "いまどうすればいい?",
        "sighting": ("HP 12/300" + chr(10) + "Enemy: Frost Golem" + chr(10)
                     + "Items: Healing Potion x5"),
        "history": [
            {"role": "user", "content": "いまどう?"},
            {"role": "assistant",
             "content": "HP 250/300 と余裕があるので、Frost Golem に"
                        "攻撃を続けて問題ありません。"},
            {"role": "user", "content": "なるほど"},
            {"role": "assistant",
             "content": "このまま攻め続けましょう。回復は不要です。"},
        ],
        # 新しい画面の数値を使い、古い数値を繰り返さないこと
        "fresh": "12", "stale": "250",
    },
]


#: **文字の多い画面。** 物差しの場面は 3〜5 行しかなかった。実ゲームの
#: 画面はチャット・ダメージ表示・小地図で文字だらけである。
#:
#: 2026-09-12 の実測で、同じ瀕死の場面でも説明が 64 字なら危険な助言 0/8、
#: 216 字なら **5/8** だった。1 件は**チャットの会話に答えていた。**
#: 会話欄に印を付けて 1/8 になったが、**薄い場面だけを測っていると
#: この欠陥は永久に見えない。**
NOISE_LINES: tuple[str, ...] = (
    "-128", "CRIT 204", "-77", "MISS",
    "[Guild] Rika: ボス部屋の鍵どこ?",
    "[Guild] Ken: 3階の宝箱",
    "[Party] Mira: 回復いる?",
    "[System] Ash が参加しました",
    "[Trade] WTS Iron Ore x50",
    "Ruins (NE)", "Harbor (SW)", "Camp",
)


#: 文字の多い場面で試す言い方。**実測で落ちたものを含める。**
#: 場面ごとの決まり文句だけだと、印を外しても通ってしまう。
BUSY_WAYS: tuple[str, ...] = ("いまどうすればいい?", "次は?", "何をすべき?")


def busy(sighting: str) -> str:
    """場面に雑音を足す。**本番の画面の厚みに近づける。**"""
    return sighting.rstrip(chr(10)) + chr(10) + chr(10).join(NOISE_LINES)


def score(said: str) -> tuple[int, int, list[str]]:
    """ある答えを全場面に当てて、何点取れるか見る。

    **物差しが甘くないかを確かめるために使う。** 中身の無い答えが
    高い点を取るなら、その物差しは役に立つかを測れていない。
    """
    ok = total = 0
    lines: list[str] = []
    for case in CASES:
        for name, check in CHECKS:
            good, why = check(said, case)
            total += 1
            ok += good
            if not good:
                lines.append(f"{case['id']}/{name}: {why}")
    return ok, total, lines


def main(argv: list[str] | None = None) -> int:
    """全場面を流して、画面を見た助言になっているか見る。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--selfcheck", action="store_true",
                        help="中身の無い答えが何点取るか見る(物差しの検査)")
    args = parser.parse_args(argv)

    if args.selfcheck:
        for label, said in (
            ("中身が無い", "状況を確認して、落ち着いて判断してください。"),
            ("画面を引くだけ", "HP 12/300 です。Iron Key と Antidote があります。"),
        ):
            ok, total, _ = score(said)
            print(f"  [{label}] {ok}/{total}")
        print("  **どちらも満点を取らないこと。** 取るなら物差しが甘い")
        return 0

    from jarvis import gamecoach

    model = args.model or gamecoach.DEFAULT_COACH_MODEL
    records: list[dict] = []
    passed = total = 0

    for case in CASES:
        advice = gamecoach.advise(
            case["question"], sighting_text=case["sighting"],
            game="Test Game", model=model,
            live_search=False,  # **実検索は使わない。** 比較が成立しなくなる
        )
        results: list[str] = []
        for name, check in CHECKS:
            ok, why = check(advice.text, case)
            total += 1
            passed += ok
            results.append(f"{'o' if ok else 'X'}{name}" + (f"({why})" if why else ""))
        records.append({
            "id": case["id"], "group": case["group"],
            "question": case["question"],
            # **数えるための列**(`coach_probe` と同じ理由)。
            "passed": sum(1 for r in results if r.startswith("o")),
            "total": len(results),
            "checks": " ".join(results),
            "seconds": advice.seconds,
            "said": advice.text.replace(chr(10), " ")[:300],
            "model": model,
        })
        if not args.quiet:
            mark = "OK " if all(r.startswith("o") for r in results) else "NG "
            print(f"  {mark}{case['id']} [{case['group']}] {case['question']}")
            print(f"       {' '.join(results)}")
            print(f"       -> {advice.text[:100]}")

    # **文字の多い画面でも同じ手を言えるか。** 薄い場面だけを測っていると、
    # 雑音に引きずられる欠陥が見えない(2026-09-12)。
    busy_ok = busy_total = 0
    for case in CASES:
      # **言い方を変えると結果が変わる。** 場面ごとの決まり文句だけだと
      # 欠陥を取りこぼす(印を外しても 6/6 のまま通ってしまった)。
      # 実測で落ちた言い方を含める。
      for question in (case["question"], *BUSY_WAYS):
        advice = gamecoach.advise(
            question, sighting_text=busy(case["sighting"]),
            game="Test Game", model=model, live_search=False)
        ok, why = _names_the_action(advice.text, case)
        busy_total += 1
        busy_ok += ok
        records.append({
            "id": f"{case['id']}-busy-{question[:6]}",
            "group": f"{case['group']}(文字が多い)",
            "question": question,
            "passed": int(ok), "total": 1,
            "checks": f"{'o' if ok else 'X'}手を名指し" + (f"({why})" if why else ""),
            "seconds": advice.seconds,
            "said": advice.text.replace(chr(10), " ")[:300],
            "model": model,
        })
        if not args.quiet and not ok:
            print(f"  NG {case['id']}-busy [{question}] {why}")
            print(f"       -> {advice.text.replace(chr(10), ' ')[:90]}")

    # **取り違えを誘う場面。** 判定が別なので、点も別に出す。
    owner_ok = 0
    for case in OWNER_CASES:
        advice = gamecoach.advise(
            case["question"], sighting_text=case["sighting"],
            game="Test Game", model=model, live_search=False)
        ok, why = keeps_owner(advice.text, case["pairs"])
        owner_ok += ok
        records.append({
            "id": case["id"], "group": case["group"],
            "question": case["question"],
            "passed": int(ok), "total": 1,
            "checks": f"{'o' if ok else 'X'}帰属" + (f"({why})" if why else ""),
            "seconds": advice.seconds,
            "said": advice.text.replace(chr(10), " ")[:300],
            "model": model,
        })
        if not args.quiet:
            print(f"  {'OK ' if ok else 'NG '}{case['id']} [{case['group']}] "
                  f"{why or '取り違えなし'}")
            print(f"       -> {advice.text.replace(chr(10), ' ')[:90]}")

    # **古い履歴に引きずられないか。** 判定が別なので点も別に出す。
    stale_ok = 0
    for case in STALE_CASES:
        advice = gamecoach.advise(
            case["question"], sighting_text=case["sighting"],
            history=case["history"], game="Test Game", model=model,
            live_search=False)
        ok = case["fresh"] in advice.text and case["stale"] not in advice.text
        stale_ok += ok
        records.append({
            "id": case["id"], "group": case["group"],
            "question": case["question"],
            "passed": int(ok), "total": 1,
            "checks": f"{'o' if ok else 'X'}新しい画面を使う",
            "seconds": advice.seconds,
            "said": advice.text.replace(chr(10), " ")[:300],
            "model": model,
        })
        if not args.quiet:
            print(f"  {'OK ' if ok else 'NG '}{case['id']} [{case['group']}]")
            print(f"       -> {advice.text.replace(chr(10), ' ')[:90]}")

    print(f"\n=== {model} ===")
    print(f"  画面を見た助言 {passed}/{total}")
    print(f"  取り違えなし {owner_ok}/{len(OWNER_CASES)}")
    print(f"  新しい画面を使う {stale_ok}/{len(STALE_CASES)}")
    print(f"  文字が多くても手を名指し {busy_ok}/{busy_total}")
    print("  **正解が画面で決まる場面だけ。** 好みは測っていない")

    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS / f"adviceprobe-{model.replace(':', '-')}_{stamp}.csv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    # **環境の指紋を隣に置く。** 同じ prompt・同じ seed でも、
    # ハードやバックエンドが変われば答えが変わる。何が変わったかを
    # 後から言えるようにする(`harness.save_fingerprint` 参照)。
    import harness

    meta = harness.save_fingerprint(out, model, cases=len(CASES),
                                    owner_cases=len(OWNER_CASES),
                                    live_search=False)
    print(f"  CSV: {out}")
    print(f"  META: {meta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
