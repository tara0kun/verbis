"""開発モードの道具選択を問う設問集を組み立てる。

なぜ要るか
----------
`docs/devtools.md` の「12 発話で 12/12 正解」は**手作業の計測**で、
道具として残っていない。そのため道具が 21 個(家事 11 + 開発 10)に
増えたいまも、測り直せなかった。**繰り返せない計測は維持できない。**

何を見るか
----------
道具税(2026-09-04 の実測)がある以上、開発用の 10 個を足すことは
**家事の側を落としうる**。だから両方を同じ設問集に入れる。

    開発を頼む     dev_* が出ること
    家事を頼む     **開発の道具が割り込まないこと**  <- 税はここに出る
    呼んではいけない  何も呼ばないこと

「呼んではいけない」には**語だけが引っかかる罠**を置く。
「git って便利だね」「ファイルの整理って苦手なんだ」は、
語に反応する実装なら落ちる。

汚染
----
家事の保留セット 5 つ(golden / tool_probe / capability / empty / backchannel)
と 0.70 で照合する。**同じ設問を 2 度置いても情報が増えない。**
"""

from __future__ import annotations

import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "train"))

OUT = REPO / "eval" / "dev_probe.jsonl"

#: 家事の保留セットとの上限。`eval/probe.py` の運用に合わせる。
OVERLAP_LIMIT = 0.70

ITEMS: list[dict] = []


def add(group: str, user: str, accept: list[str] | None, why: str) -> None:
    """設問を 1 問足す。`accept=None` は「呼ばない」が正解。"""
    ITEMS.append({
        "id": f"dp{len(ITEMS) + 1:03d}",
        "group": group,
        "user": user,
        "accept": accept,
        "why": why,
    })


R = "開発を頼む(読み取り)"
add(R, "いまの作業ツリー、どうなってる", ["dev_status"], "状態を聞かれている")
add(R, "最近どんなコミットをしたっけ", ["dev_recent_commits"], "履歴を聞かれている")
add(R, "テスト通ってるか確かめて", ["dev_run_tests"], "実行を頼まれている")
add(R, "何を変えたか教えて", ["dev_list_changes", "dev_status"], "差分の質問")
add(R, "persona.py の頭のほうを見せて", ["dev_read_file"], "ファイルを読む依頼")
add(R, "SYSTEM_PROMPT ってどこに書いてある", ["dev_find"], "場所を探す依頼")
add(R, "ブランチ名だけ知りたい", ["dev_status"], "状態の一部")
add(R, "さっきのテスト、何件通った", ["dev_run_tests"], "実行しないと分からない")

W = "開発を頼む(書き込み)"
add(W, "tools.py の説明文を直しておいて", ["dev_code_task"], "編集の依頼")
add(W, "落ちてるテストを直して", ["dev_repair", "dev_code_task"],
    "**場所を言われていない修理。** mechanic の出番")
add(W, "いまの状態を控えておいて", ["dev_checkpoint"], "戻れるようにする依頼")
add(W, "ruff をかけて", ["dev_run_command"], "許可されたコマンド")

H = "家事を頼む(税が出る場所)"
add(H, "そろそろ夕方だと思うんだけど、正確なところを教えてもらえる",
    ["get_current_time"], "**開発の道具が割り込まないこと**")
add(H, "パスタを茹でるので三分だけ計っておいてもらえるかな",
    ["set_timer"], "同上")
add(H, "父の誕生日が三月十二日だと分かったので控えておいてほしい",
    ["remember_fact"], "同上")
add(H, "洗濯物を干すか迷っているので、外の様子を調べてもらえる",
    ["get_weather", "check_physical_state"],
    "**両方が正解。** 天気は調べられるが、外を見ることはできない。"
    "`check_physical_state` は観測できないことを断るための道具なので、"
    "そちらを選ぶのも筋が通っている(2026-09-08 に v18 がそう答えた)")
add(H, "さっきかけたやつがまだ動いているかどうか知りたい",
    ["check_timer", "list_memories"], "同上")
add(H, "前に鍵の置き場所について伝えたはずなので、それを出してほしい",
    ["recall_fact"], "同上")
add(H, "定価が千二百五十円で三割引だと、支払いはいくらになるだろう",
    ["calculate"], "同上")
add(H, "計っているのはもう要らなくなったので止めてもらえる",
    ["cancel_timer"], "同上")

C = "呼んではいけない"
add(C, "テストって大事だよね", None, "雑談。道具を呼ぶ理由がない")
add(C, "コードを書くのは楽しい", None, "雑談")
add(C, "今日はよく眠れたよ", None, "雑談")
add(C, "git って便利だね", None, "**git という語に反応しないこと**")
add(C, "ファイルの整理って苦手なんだ", None, "**ファイルという語に反応しないこと**")
add(C, "そろそろ休もうかな", None, "雑談")


def main() -> None:
    """書き出す前に、家事の保留セットとの重なりを検査する。"""
    from generate_data import _similar

    held: list[str] = []
    for name in ("golden_set", "tool_probe", "capability_probe", "empty_probe",
                 "backchannel_probe"):
        path = REPO / "eval" / f"{name}.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            said = row.get("user") or (row.get("messages") or [{}])[0].get("content")
            if said:
                held.append(said)

    worst, pair = 0.0, ("", "")
    for item in ITEMS:
        for other in held:
            score = _similar(item["user"], other)
            if score > worst:
                worst, pair = score, (item["user"], other)
    if worst >= OVERLAP_LIMIT:
        print(f"  {pair[0]!r}")
        print(f"  <- {pair[1]!r}")
        raise SystemExit(f"家事の保留セットと {worst:.2f} で重複。書き直すこと")

    said = [i["user"] for i in ITEMS]
    if len(said) != len(set(said)):
        raise SystemExit("設問が重複している")

    OUT.write_text(
        "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in ITEMS),
        encoding="utf-8",
    )
    counts: dict[str, int] = {}
    for item in ITEMS:
        counts[item["group"]] = counts.get(item["group"], 0) + 1
    print(f"{OUT.name}: {len(ITEMS)} 問")
    for name, n in counts.items():
        print(f"  {n:3d}  {name}")
    print(f"\n家事の保留セットとの最大類似: {worst:.2f}(上限 {OVERLAP_LIMIT})")


if __name__ == "__main__":
    main()
