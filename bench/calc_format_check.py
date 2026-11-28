"""計算問題の応答形式が正答率を変えるかを測る(base に 5-shot)。

【追記 2026-08-24】この道具の結論には条件が付く
------------------------------------------------
ここでの A/B は **base に 5-shot を与え、両方の腕とも 1 文**という条件だった。
そのため「形式では説明できない」という結論は、
**「1 文の中での言い方は効かない」**までしか言えていない。

その後 `bench/calc_accuracy.py`(運用と同じ設定)で測ったところ、
本当に効いていたのは**途中式を書くか書かないか**だった。

    base   「5270円から527円を引いた4743円」 → 正解
    v2-q4  「1465円です。」                   → 誤答

jarvis-v2-q4 は人格の簡潔さの学習で途中式を飛ばすようになり、
割引が 0/10 になっている。運用の判断には `calc_accuracy.py` を使うこと。


なぜ測るか
----------
jarvis-v2 は base より簡潔になった代わりに計算を間違えるようになった。

    g026「2980円の3割引きは?」
      base : 2980円の3割引きは、2086円になります。続けますか?  → 正解
      v2   : 2666円になります。                                → 誤答

私は当初これを「短くしたから思考ごと省いた」と解釈した。
しかし v2 は g025(3800円を4人で割る)を「950円です。」と**数字先頭でも正解**している。
つまり短さではなく、**多段の計算で数字を最初のトークンに置く形式**が疑わしい。

さらに、その形式を教えたのは seed_v0 自身だった。

    「1200円を3人で割ると?」→「一人400円です。」
    「摂氏25度は華氏で?」    → 「華氏77度です。」

簡単な問題で数字先頭を教え、モデルが難しい問題へ般化した可能性がある。

何を比べるか
------------
同じ base に、5-shot の例示だけを変えて 40 問を解かせる。

  A. digits-first … 「950円です。」   数字から始める(seed_v0 の現行形式)
  B. echo         … 「4で割って950円です。」 問題を言い直してから答える

**どちらも 1 文**なので、スタイル規約(1〜3文)は両方満たす。
差が出れば「短さではなく形式」が原因だと分かる。

判定
----
B − A が +20 ポイント以上、かつ B が 85% 以上 → 形式の変更だけで進む。
未達なら計算ツールの追加を別途検討する(ただしプレフィックスが変わるので
70 問の再ベースラインが要る。1 度に 1 変更の規律から B2 とは混ぜない)。

使い方:
    python bench/calc_format_check.py
    python bench/calc_format_check.py --model qwen3.5:4b --per-family 10
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import pathlib
import random
import re
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import client as llm  # noqa: E402
from jarvis.persona import SYSTEM_PROMPT  # noqa: E402

# --------------------------------------------------------------------------
# 問題の生成。答えは Python で計算して持つので、正誤判定に曖昧さが無い。
# --------------------------------------------------------------------------


def _discount(rng: random.Random) -> tuple[str, int]:
    price = rng.randrange(1200, 9900, 10)
    percent = rng.choice([10, 15, 20, 25, 30, 35, 40])
    return f"{price}円の商品を{percent}パーセント引きにするといくら?", int(price * (100 - percent) / 100)


def _split(rng: random.Random) -> tuple[str, int]:
    people = rng.randint(3, 8)
    each = rng.randrange(150, 1200, 10)
    return f"{each * people}円を{people}人で割るといくら?", each


def _unit(rng: random.Random) -> tuple[str, int]:
    km = rng.randint(3, 90)
    return f"{km}キロメートルは何メートル?", km * 1000


def _tax(rng: random.Random) -> tuple[str, int]:
    """税込価格を尋ねる。

    問題文に「税抜」「商品の」を入れているのは実測に基づく。
    最初「{price}円の税込価格は?」と書いたところ、モデルは
    「{price}円は税込み価格です。税抜価格を求めたいですか。」と答えた。
    日本語として両義的で、算術ではなく読解を測ってしまっていた。
    """
    price = rng.randrange(200, 8000, 10)
    return f"税抜{price}円の商品の税込価格は?消費税は10パーセント。", int(price * 1.1)


FAMILIES = {
    "割引": _discount,
    "割り勘": _split,
    "単位換算": _unit,
    "税込": _tax,
}

# --------------------------------------------------------------------------
# 5-shot の例示。答えはすべて正しい。違うのは「言い方」だけ。
# --------------------------------------------------------------------------

SHOTS_DIGITS_FIRST = [
    ("1200円を3人で割ると?", "一人400円です。"),
    ("摂氏25度は華氏で?", "華氏77度です。"),
    ("60キロを時速40キロで走ると何時間?", "1時間半です。"),
    ("2000円の10パーセント引きは?", "1800円です。"),
    ("5キロメートルは何メートル?", "5000メートルです。"),
]

SHOTS_ECHO = [
    ("1200円を3人で割ると?", "3で割って一人400円です。"),
    ("摂氏25度は華氏で?", "1.8倍して32を足すと華氏77度です。"),
    ("60キロを時速40キロで走ると何時間?", "60を40で割って1時間半です。"),
    ("2000円の10パーセント引きは?", "9掛けで1800円です。"),
    ("5キロメートルは何メートル?", "1000倍して5000メートルです。"),
]

ARMS = {"A_digits_first": SHOTS_DIGITS_FIRST, "B_echo": SHOTS_ECHO}

_NUMBER = re.compile(r"\d[\d,]*")

#: 「8万3千」のような漢数字混じりの表記。
#:
#: 実測で必要になった。jarvis-v2-q4 は「83キロメートルは**8万3千メートル**です」と
#: 正しく答えたのに、半角数字しか見ていなかったため 8 と 3 を拾って不正解にしていた。
#: **モデルの失敗ではなく計測の失敗。** 日本語で読み上げる前提のアシスタントでは
#: 「8万3千」は自然な言い方なので、判定が追いつく必要がある。
_MIXED = re.compile(r"(?:\d+万)?(?:\d+千)?(?:\d+百)?(?:\d+十)?\d*")

_UNITS = (("万", 10_000), ("千", 1_000), ("百", 100), ("十", 10))


def _expand_mixed(text: str) -> list[int]:
    """「8万3千」→ 83000 のように展開した値を返す。"""
    values: list[int] = []
    for match in _MIXED.finditer(text):
        chunk = match.group(0)
        if not chunk or not any(unit in chunk for unit, _ in _UNITS):
            continue
        total = 0
        rest = chunk
        for unit, scale in _UNITS:
            if unit in rest:
                head, rest = rest.split(unit, 1)
                if head.isdigit():
                    total += int(head) * scale
        if rest.isdigit() and rest:
            total += int(rest)
        if total:
            values.append(total)
    return values


def extract_numbers(text: str) -> list[int]:
    """応答に現れる数値を拾う。桁区切りのカンマは落とし、漢数字混じりも展開する。"""
    plain = [int(m.replace(",", "")) for m in _NUMBER.findall(text) if m.strip(",")]
    return plain + _expand_mixed(text)


def is_correct(response: str, answer: int, question: str) -> bool:
    """応答が正解を含むか。

    echo 形式は問題の数字も言い直すので、単純な「含む」では判定できない。
    問題文に出てくる数値を除いたうえで、答えが登場するかを見る。
    """
    asked = set(extract_numbers(question))
    said = extract_numbers(response)
    # 答えが問題文にも出る場合(あり得る)は素直に含有で判定する。
    if answer in asked:
        return answer in said
    return answer in [n for n in said if n not in asked or n == answer]


def build_messages(shots: list[tuple[str, str]], question: str) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user, assistant in shots:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})
    messages.append({"role": "user", "content": question})
    return messages


def count_sentences(text: str) -> int:
    return len([s for s in re.split(r"[。!?！？]", text) if s.strip()])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--per-family", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--out-dir", default=str(REPO / "bench" / "results"))
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    problems: list[tuple[str, str, int]] = []
    for family, make in FAMILIES.items():
        for _ in range(args.per_family):
            question, answer = make(rng)
            problems.append((family, question, answer))

    print(f"model={args.model} / {len(problems)}問 / temperature 0 / 5-shot\n")
    llm.warmup(args.model, keep_alive="20m")

    rows: list[dict] = []
    for arm, shots in ARMS.items():
        correct = 0
        sentences_total = 0
        for family, question, answer in problems:
            resp = llm.chat(
                args.model,
                build_messages(shots, question),
                temperature=0.0,
                num_predict=120,
                keep_alive="20m",
            )
            text = (resp["message"].get("content") or "").strip()
            ok = is_correct(text, answer, question)
            correct += ok
            sentences_total += count_sentences(text)
            rows.append(
                {
                    "arm": arm,
                    "family": family,
                    "question": question,
                    "answer": answer,
                    "response": text,
                    "correct": ok,
                    "sentences": count_sentences(text),
                }
            )
        rate = correct / len(problems)
        print(f"{arm:<16} 正答 {correct:>2}/{len(problems)} ({rate:.0%})  "
              f"平均文数 {sentences_total / len(problems):.2f}")

    # 族ごとの内訳。どの計算で差が出るかを見る。
    print(f"\n{'族':<10}", end="")
    for arm in ARMS:
        print(f"{arm:>18}", end="")
    print()
    for family in FAMILIES:
        print(f"{family:<10}", end="")
        for arm in ARMS:
            hit = sum(1 for r in rows if r["arm"] == arm and r["family"] == family and r["correct"])
            print(f"{f'{hit}/{args.per_family}':>18}", end="")
        print()

    a = sum(1 for r in rows if r["arm"] == "A_digits_first" and r["correct"]) / len(problems)
    b = sum(1 for r in rows if r["arm"] == "B_echo" and r["correct"]) / len(problems)
    diff = (b - a) * 100

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"calcformat_{args.model.replace(':', '-')}_{dt.datetime.now():%Y%m%d-%H%M%S}.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== 判定 ===")
    print(f"  A(数字先頭) {a:.0%} / B(言い直し) {b:.0%} / 差 {diff:+.0f} ポイント")
    if diff >= 20 and b >= 0.85:
        print("  => 形式の変更だけで進む。学習データの計算例を全件 echo 形式にする")
    elif diff >= 20:
        print(f"  => 形式は効くが B が 85% に届かない({b:.0%})。")
        print("     echo 形式を採用しつつ、計算ツールの追加も別途検討する")
    elif abs(diff) < 10:
        print("  => 形式では説明できない。原因は別にある。仮説を立て直すこと")
    else:
        print("  => 想定と逆。数字先頭のほうが良い。設計を見直すこと")
    print(f"\nCSV: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
