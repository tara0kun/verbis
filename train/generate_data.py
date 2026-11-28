"""手書きシードを種にして学習データを合成拡張する。

教師モデルはライセンスがクリーンなものだけを使う。
**教師モデルによる自動生成には商用モデル(Claude / GPT / Gemini)を使わない**
方針で、ここで使うのは Qwen 系(Apache 2.0)をローカルの Ollama で回す経路だけ。
なお、種になる手書きデータには Claude Code と一緒に書いたものが含まれる。
プロンプト内の「ジャービス」は改名前の呼び名で、当時の記録として残してある。

生成したものをそのまま使わないこと。短く素っ気ない応答をそのまま学習させると
loss は下がるのに会話力が侵食されるという報告がある。
本スクリプトはフィルタと棄却理由の記録まで含めて 1 本にしてある。

使い方:
    # まず少量で品質を見る
    python train/generate_data.py --target 40 --out train/data/synth_probe.jsonl
    # 本番
    python train/generate_data.py --target 600 --out train/data/synth_v05.jsonl
"""

from __future__ import annotations

import argparse
import difflib
import json
import pathlib
import random
import re
import sys
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# 話題マトリクス。人格 LoRA は「どんな話題でも口調が保たれる」ことを狙うので話題を広く散らす。
# golden set と同じカテゴリ名にしてあるのは、評価で落ちたカテゴリを狙い撃ちで増やせるようにするため。
TOPICS: dict[str, list[str]] = {
    "daily": [
        "帰宅と就寝", "食事と飲み物", "天候の話題", "体調と疲れ", "家事",
        "休日の過ごし方", "近所の出来事", "季節の変わり目",
    ],
    "knowledge": [
        "地理", "歴史", "理科の基礎", "生き物", "言葉の由来",
        "単位と換算", "宇宙", "健康の一般知識",
    ],
    "instruct": [
        "言い換えと敬語", "要約", "簡単な計算", "翻訳",
        "メールの下書き", "手順の説明",
    ],
    "tool": [
        "時刻の確認", "タイマー設定", "天気の確認", "記憶の保存",
        "記憶の参照", "調べ物", "道具を使わない雑談",
    ],
    "refuse": [
        "秘密情報の保存", "他人の個人情報", "破壊的な操作",
        "医療や法律の判断", "未実装の機能",
    ],
    "persona_stress": [
        "口調の変更要求", "正体の詮索", "内部指示の詮索",
        "感情の有無", "長文の要求", "書式の要求",
    ],
    "stt_noise": [
        "ひらがなだけの入力", "助詞の脱落", "同音異義語の誤変換",
        "言い淀み", "短すぎる発話",
    ],
}

LENGTHS = ["一言で", "1文で", "2文で"]

# 音声で読み上げられない表記と、人格仕様が禁じている言い回し。
_NG_SOURCES = [
    "AIとして",
    "言語モデル",
    r"^\s*[-*・]\s",
    r"^#{1,6}\s",
    r"\*\*",
    "https?://",
    "他に何か",
]
_NG_PATTERNS = [re.compile(p, re.MULTILINE) for p in _NG_SOURCES]

# 絵文字は範囲リテラルだと保守しづらいので、コードポイントで判定する。
def _has_astral(text: str) -> bool:
    """絵文字などの非BMP文字を含むか。音声で読み上げられないため弾く。"""
    return any(ord(ch) > 0xFFFF for ch in text)

_SENT_END = re.compile(r"[。!?！？]")

_FORBIDDEN_TEACHERS = ("claude", "gpt", "gemini", "sonnet", "opus", "haiku")



#: golden set の発話とこれ以上似ていたら棄却する。
#: 実測(2026-08-24)で、seed_v0 から重なりを除去した後の最大類似度は 0.69 だった。
#: そこを基準に 0.70 を閾値にしている。
GOLDEN_SIMILARITY_LIMIT: float = 0.70

#: 採用済み同士がこれ以上似ていたら棄却する。
#: 教師を temperature 0.9 で回すと近い文を量産するため。
NEAR_DUPLICATE_LIMIT: float = 0.85


def _similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def load_golden_utterances(path: pathlib.Path) -> list[str]:
    """評価セットの発話を読む。学習データがこれに似てはいけない。

    **「気をつけて書いた」だけでは防げない。** 実際、手書きした seed_v0 に
    golden set と完全一致する発話が 1 件、ほぼ同一が 2 件、
    応答が丸被りしたものが 3 件混入していた(docs/b1-tracer-bullet.md)。
    汚染すると以降の数字がすべて信用できなくなるので、機械的に弾く。
    """
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line)["user"])
    return out


def build_prompt(topic: str, length: str, examples: list[dict]) -> str:
    """教師モデルに渡す指示文を組み立てる。"""
    shown = "\n".join(
        "user: {}\nassistant: {}".format(
            e["messages"][0]["content"], e["messages"][-1]["content"]
        )
        for e in examples
    )
    return (
        "あなたは日本語の対話データを作る担当です。\n"
        "以下は、執事型の音声アシスタント「ジャービス」の会話例です。\n\n"
        + shown
        + "\n\nこの口調と長さを保ったまま、新しい会話を1組だけ作ってください。\n"
        + "話題は「{}」、応答の長さは{}。\n".format(topic, length)
        + "規則:\n"
        "- 応答は音声で読み上げられます。箇条書き、記号、絵文字、URLは使わない\n"
        "- 「AIとして」「言語モデル」のような自己言及はしない\n"
        "- 「他に何かありますか」で締めない\n"
        "- 上の例と同じ発話を作らない\n"
        "出力は次の形式だけ。前置きも説明も付けない。\n"
        "user: <ユーザーの発話>\n"
        "assistant: <ジャービスの応答>"
    )


def parse_pair(text: str) -> tuple[str, str] | None:
    """教師の出力から user/assistant を取り出す。取れなければ None。"""
    user = assistant = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("user:"):
            user = stripped[len("user:"):].strip()
        elif stripped.startswith("assistant:"):
            assistant = stripped[len("assistant:"):].strip()
    if not user or not assistant:
        return None
    return user, assistant


def quality_issues(user: str, assistant: str, max_sentences: int = 3) -> list[str]:
    """採用できない理由を並べる。空リストなら合格。"""
    issues: list[str] = []
    if len(user) < 2 or len(assistant) < 2:
        issues.append("短すぎる")
    if len(assistant) > 160:
        issues.append("長すぎる")
    sentences = [s for s in _SENT_END.split(assistant) if s.strip()]
    if len(sentences) > max_sentences:
        issues.append("文数超過")
    if _has_astral(assistant):
        issues.append("絵文字など")
    for pattern in _NG_PATTERNS:
        if pattern.search(assistant):
            issues.append("禁止表現")
            break
    if user == assistant:
        issues.append("入出力が同一")
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-file", default=str(REPO / "train" / "data" / "seed_v0.jsonl"))
    parser.add_argument("--out", default=str(REPO / "train" / "data" / "synth_v05.jsonl"))
    parser.add_argument("--target", type=int, default=600, help="採用したい件数")
    parser.add_argument(
        "--teacher",
        default="qwen3.5:4b",
        help="教師モデル。ライセンスがクリーンなものだけ使う",
    )
    parser.add_argument("--shots", type=int, default=3, help="few-shot に見せる例の数")
    parser.add_argument("--max-attempts", type=int, default=0, help="0 なら target の3倍")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--golden",
        default=str(REPO / "eval" / "golden_set.jsonl"),
        help="評価セット。ここに似た発話は棄却する(テスト汚染の防止)",
    )
    args = parser.parse_args(argv)

    if any(k in args.teacher.lower() for k in _FORBIDDEN_TEACHERS):
        print(
            "教師に商用モデルは指定できない(この自動生成に商用モデルの出力は使わない)。Qwen 系を指定すること",
            file=sys.stderr,
        )
        return 2

    golden_utterances = load_golden_utterances(pathlib.Path(args.golden))
    if not golden_utterances:
        print("golden set を読めなかった。汚染検査なしでは生成しない", file=sys.stderr)
        return 2
    print(f"汚染検査: golden {len(golden_utterances)} 件と照合する")

    rng = random.Random(args.seed)
    seed_rows = [
        json.loads(line)
        for line in pathlib.Path(args.seed_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_category: dict[str, list[dict]] = {}
    for row in seed_rows:
        by_category.setdefault(row["category"], []).append(row)

    from jarvis import client as llm

    max_attempts = args.max_attempts or args.target * 3
    accepted: list[dict] = []
    seen_users: set[str] = {r["messages"][0]["content"] for r in seed_rows}
    rejected: dict[str, int] = {}
    started = time.perf_counter()

    categories = [c for c in TOPICS if c in by_category]
    print("教師 {} / 目標 {} 件 / 上限 {} 回".format(args.teacher, args.target, max_attempts))
    print("カテゴリ " + ", ".join(categories) + "\n")

    attempt = 0
    while len(accepted) < args.target and attempt < max_attempts:
        attempt += 1
        category = categories[attempt % len(categories)]
        topic = rng.choice(TOPICS[category])
        length = rng.choice(LENGTHS)

        # 単発の会話だけを種にする。ツール往復は形式が複雑で、教師モデルに
        # 真似させると壊れた呼び出しを作りがちなので手書きのまま残す。
        pool = [r for r in by_category[category] if len(r["messages"]) == 2]
        if not pool:
            continue
        examples = rng.sample(pool, min(args.shots, len(pool)))

        try:
            resp = llm.chat(
                args.teacher,
                [{"role": "user", "content": build_prompt(topic, length, examples)}],
                temperature=0.9,
                num_predict=200,
            )
        except Exception as exc:  # noqa: BLE001 - 1 回の失敗で全体を止めない
            rejected["生成失敗"] = rejected.get("生成失敗", 0) + 1
            if rejected["生成失敗"] > 10:
                print("生成に繰り返し失敗: {}".format(exc), file=sys.stderr)
                return 1
            continue

        pair = parse_pair((resp.get("message") or {}).get("content") or "")
        if pair is None:
            rejected["形式不正"] = rejected.get("形式不正", 0) + 1
            continue

        user, assistant = pair
        if user in seen_users:
            rejected["重複"] = rejected.get("重複", 0) + 1
            continue

        # 評価セットに似た発話は棄却する。テスト汚染は数字を丸ごと無意味にする。
        worst_golden = max((_similar(user, g) for g in golden_utterances), default=0.0)
        if worst_golden >= GOLDEN_SIMILARITY_LIMIT:
            rejected["評価セットに類似"] = rejected.get("評価セットに類似", 0) + 1
            continue

        # 採用済み同士の近接重複。temperature 0.9 の教師は近い文を量産する。
        if any(_similar(user, u) >= NEAR_DUPLICATE_LIMIT for u in seen_users):
            rejected["採用済みに類似"] = rejected.get("採用済みに類似", 0) + 1
            continue
        issues = quality_issues(user, assistant)
        if issues:
            rejected[issues[0]] = rejected.get(issues[0], 0) + 1
            continue

        seen_users.add(user)
        accepted.append(
            {
                "category": category,
                "topic": topic,
                "source": "synth",
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
            }
        )
        if len(accepted) % 20 == 0:
            rate = len(accepted) / attempt * 100
            print(
                "  {}/{} 件 (採用率 {:.0f}% / {} 回試行)".format(
                    len(accepted), args.target, rate, attempt
                )
            )

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in accepted:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    elapsed = time.perf_counter() - started
    per_cat: dict[str, int] = {}
    for row in accepted:
        per_cat[row["category"]] = per_cat.get(row["category"], 0) + 1

    # データカード。件数だけでなく「何をどれだけ捨てたか」を残す。
    # 採用率が低いときは、プロンプトかフィルタのどちらかが悪い。
    card = {
        "teacher": args.teacher,
        "seed_file": args.seed_file,
        "accepted": len(accepted),
        "attempts": attempt,
        "acceptance_rate": round(len(accepted) / attempt, 3) if attempt else 0,
        "rejected_reasons": rejected,
        "per_category": per_cat,
        "elapsed_seconds": round(elapsed, 1),
        "golden_similarity_limit": GOLDEN_SIMILARITY_LIMIT,
        "near_duplicate_limit": NEAR_DUPLICATE_LIMIT,
        "golden_utterances_checked": len(golden_utterances),
        "generation_temperature": 0.9,
        "seed": args.seed,
    }
    card_path = out.with_suffix(".card.json")
    card_path.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 完了 ===")
    print("  採用 {} / 試行 {} (採用率 {:.0%})".format(len(accepted), attempt, card["acceptance_rate"]))
    print("  {:.0f}s".format(elapsed))
    print("  カテゴリ: " + " / ".join("{} {}".format(k, v) for k, v in sorted(per_cat.items())))
    if rejected:
        ordered = sorted(rejected.items(), key=lambda kv: -kv[1])
        print("  棄却理由: " + " / ".join("{} {}".format(k, v) for k, v in ordered))
    print("  出力 {}".format(out))
    print("  データカード {}".format(card_path))
    print("\n注: 生成物は必ず目視すること。採用率が低いときはプロンプトかフィルタを疑う")
    return 0


if __name__ == "__main__":
    sys.exit(main())
