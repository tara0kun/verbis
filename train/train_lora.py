"""人格 LoRA を焼く。B1 のトレーサーバレット。

目的は品質ではなく、**パイプラインが 1 本通ること**。
chat template のずれ、EOS の不一致、loss マスキングの漏れといった
定番の事故を、小さい構成のうちに踏み抜いておく。

推論時と同じ SYSTEM_PROMPT を全件に前置きする。人格の骨格は SYSTEM に置き、
LoRA は口調とウィットの安定化に絞るという分担のため、
学習時と推論時で SYSTEM がずれると効果が測れなくなる。

使い方:
    .venv-train\\Scripts\\python.exe train\\train_lora.py --dry-run   # 描画だけ確認
    .venv-train\\Scripts\\python.exe train\\train_lora.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Final
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# jarvis パッケージは対話用 venv 向けだが、persona は純粋な文字列定数なので
# 学習用 venv からも読める。ここを共有することで学習と推論の SYSTEM が必ず一致する。
from jarvis.persona import PERSONA_VERSION, SYSTEM_PROMPT  # noqa: E402
from jarvis.tools import TOOLS  # noqa: E402


def vram() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return int(out.splitlines()[0])


def load_seed(path: pathlib.Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


#: 照合する保留セットと、その上限。
#:
#: **golden だけ見ていたのでは足りない。** 2026-08-25 のセッションで、
#: 学習データを書くたびに保留セットと重なった。3 回とも人手で気づいたが、
#: 番人は golden しか見ていなかったので**気づかなければ素通りしていた。**
#:
#:   「オリンピックって何年おきだっけ」  tool_probe と **完全一致(1.00)**
#:   「エベレストの標高って何メートルだっけ」  golden g013 と同じ形(0.62)
#:   「二階の電気、つけっぱなしになってない?」  empty_probe e016 と 0.76
#:
#: 3 件目はまさに**直そうとしている設問そのもの**だった。
#: 通してしまえば「直った」という数字が出るが、その数字は嘘になる。
#:
#: golden の上限が緩いのは、golden が学習データと同じ発想で作ってあり
#: 多少似るのは避けられないため。保留セットは別の角度で測るためのものなので
#: より厳しくする。
HELD_OUT_SETS: Final[tuple[tuple[str, float], ...]] = (
    ("golden_set.jsonl", 0.70),
    ("tool_probe.jsonl", 0.65),
    ("capability_probe.jsonl", 0.65),
    ("empty_probe.jsonl", 0.65),
    # 2026-09-03 追加。**それまで一度も見ていなかった。** 相槌 22 問は
    # 物差しとして使っているのに番人の対象外で、汚染したまま焼ける状態だった。
    ("backchannel_probe.jsonl", 0.65),
    # 2026-09-07 追加。コード作業の 1 手目 44 問。
    ("code_probe.jsonl", 0.65),
)

#: 上限は超えないが近い、を可視化する境目。
#:
#: **上限だけを見ていると「あと 0.01」が「問題なし」と表示される。**
#: 218 件を焼いたとき番人は 4 セットの最大値だけを出して合格と言ったが、
#: 実際には 45 行が 0.50 を超え、golden で 16 問・probe で 16 問が影に入っていた。
#: 運用基準(保留セットとの類似度は 0.50 以下)では保留 <=0.50 で、
#: 上限 0.65 との差の帯にこそ問題が溜まる。**止めないが、必ず見せる。**
WARN_SIMILARITY: Final[float] = 0.50


def _load_utterances(path: pathlib.Path) -> list[str]:
    """保留セットの発話を読む。無ければ空。"""
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            user = json.loads(line).get("user")
            if user:
                out.append(user)
    return out


def _assert_not_contaminated(rows: list[dict]) -> None:
    """学習データが評価セットと重なっていないことを確かめる。

    生成器にも同じゲートがあるが、手書きの seed を人手で編集したときに
    すり抜ける。実際に一度 6 件混入させたことがあるので焼く直前に見る。

    **golden だけでなく保留セット全部と照合する。** golden しか見ていなかった
    ころ、保留セットとの重なりは人手でしか止まっていなかった。
    """
    sys.path.insert(0, str(REPO / "train"))
    from generate_data import _similar

    learned = [row["messages"][0]["content"] for row in rows]
    worst_overall = 0.0
    # 保留設問ごとの最大類似。**どの評価設問に影が差しているか**を出すために持つ。
    # 「学習データ側の最大は何か」より「その数字はどの設問で信用できないか」の
    # ほうが、あとで結果を読むときに効く。
    shadowed: list[tuple[float, str, str, str]] = []
    for name, limit in HELD_OUT_SETS:
        held = _load_utterances(REPO / "eval" / name)
        if not held:
            print(f"  汚染検査: {name} が無いので飛ばす")
            continue
        worst = 0.0
        pair = ("", "")
        for other in held:
            best_for_held = 0.0
            best_train = ""
            for user in learned:
                score = _similar(user, other)
                if score > best_for_held:
                    best_for_held, best_train = score, user
            if best_for_held > worst:
                worst, pair = best_for_held, (best_train, other)
            if best_for_held >= WARN_SIMILARITY:
                shadowed.append((best_for_held, name, best_train, other))
        worst_overall = max(worst_overall, worst)
        if worst >= limit:
            raise SystemExit(chr(10).join([
                f"学習データが {name} と類似 {worst:.2f} (上限 {limit})",
                f"  学習: {pair[0]!r}",
                f"  評価: {pair[1]!r}",
                "この状態で焼くと、その保留セットの数字が意味を持たない。",
            ]))
        near = sum(1 for s, n, _, _ in shadowed if n == name)
        print(f"  汚染検査: {name} {len(held)}件 最大 {worst:.2f} (上限 {limit}) "
              f"/ {WARN_SIMILARITY} 以上 {near}問 ok")
    print(f"  汚染検査: 全体の最大類似 {worst_overall:.2f} — 上限は超えていない")

    # **合格しても黙らない。** 上限を超えなかったことと、
    # その保留セットの数字が信用できることは別である。
    if shadowed:
        shadowed.sort(reverse=True)
        print(f"  影に入った保留設問 {len(shadowed)}問 ({WARN_SIMILARITY} 以上)。"
              "この設問の結果は held-out として読めない:")
        for score, name, train_u, held_u in shadowed[:10]:
            print(f"    {score:.2f} [{name.removesuffix('.jsonl')}] {held_u}")
            print(f"         <- 学習: {train_u}")
        if len(shadowed) > 10:
            print(f"    ... 他 {len(shadowed) - 10}問")

#: いま焼いているプロファイル。`--profile` で切り替える。
#:
#: **推論時と同じ SYSTEM・同じ道具定義で焼かないと、効果が測れない。**
#: このリポジトリは既に一度これを踏んでいる(2026-08-24、v0):
#: 道具なしで焼いたものを道具ありで測って 36/70 -> 25/70。
#: system と user の間に 1,361 tok の道具定義が挿入され、分布外になった。
#:
#: 家事とコードでは **SYSTEM も道具も別物**なので、同じ扱いはできない。
#:   home  jarvis.persona.SYSTEM_PROMPT + jarvis.tools.TOOLS(11 個)
#:   code  jarvis.codeagent._SYSTEM      + AGENT_TOOLS(6 個)
_ACTIVE_SYSTEM: str = SYSTEM_PROMPT
_ACTIVE_TOOLS: list = list(TOOLS)


def set_profile(name: str) -> None:
    """焼く相手を家事かコードかで切り替える。"""
    global _ACTIVE_SYSTEM, _ACTIVE_TOOLS
    if name == "home":
        _ACTIVE_SYSTEM, _ACTIVE_TOOLS = SYSTEM_PROMPT, list(TOOLS)
        return
    if name == "code":
        from jarvis import codeagent

        _ACTIVE_SYSTEM, _ACTIVE_TOOLS = codeagent._SYSTEM, list(codeagent.AGENT_TOOLS)
        return
    raise SystemExit(f"知らないプロファイル: {name}")


def profile_of(row: dict) -> tuple[str, list]:
    """その行に付ける SYSTEM と道具。

    **行が `profile` を持っていればそれに従う。** 家事とコードでは
    SYSTEM も道具の数も違う(11 個 対 6 個)ので、1 本に混ぜて焼くには
    行ごとに正しい形を付ける必要がある。推論時と違う形で学習すると
    効果が測れないのは v0 で踏んだ型(36/70 -> 25/70)。
    """
    name = row.get("profile")
    if name == "home":
        return SYSTEM_PROMPT, list(TOOLS)
    if name == "code":
        from jarvis import codeagent

        return codeagent._SYSTEM, list(codeagent.AGENT_TOOLS)
    return _ACTIVE_SYSTEM, _ACTIVE_TOOLS


def to_messages(row: dict) -> list[dict]:
    """SYSTEM を前置きした messages 列にする。"""
    system, _ = profile_of(row)
    return [{"role": "system", "content": system}, *row["messages"]]


#: 学習を始めるのに要る VRAM の空き(MiB)。
#:
#: **走らせる前に見る。** 2026-08-25 に v13 がこれで落ちた:
#:   RuntimeError: Unsloth: No or negligible GPU memory available
#:                 for fused cross entropy.
#: 直前に評価を回していたため Ollama が 2 モデルを常駐させており(keep_alive 30分)、
#: 8151 MiB のうち 4496 MiB が埋まっていた。実測では学習に 4878〜7231 MiB 使う。
#: ディスクのときと同じ型で、**始まってから 12 分後に落ちる**のが最も高くつく。
REQUIRED_FREE_VRAM_MIB = 6000


def free_vram_mib() -> int | None:
    """VRAM の空き(MiB)。nvidia-smi が無ければ None。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None
    used, total = (int(x.strip()) for x in out.split(",")[:2])
    return total - used


def free_ollama_vram() -> None:
    """Ollama が常駐させているモデルを外す。

    評価を回した直後に学習を始めると、keep_alive 30 分のあいだ VRAM が
    埋まったままになる。**待つ理由が無いので外す。**
    """
    try:
        out = subprocess.run(["ollama", "ps"], capture_output=True,
                             text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return
    names = [line.split()[0] for line in out.splitlines()[1:] if line.strip()]
    for name in names:
        print(f"  Ollama から外す: {name}")
        try:
            subprocess.run(["ollama", "stop", name], capture_output=True,
                           timeout=30, check=False)
        except (OSError, subprocess.SubprocessError):
            pass

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="unsloth/Qwen3.5-4B")
    # 複数指定できるのは、手書きの seed と機械生成の道具データを混ぜるため。
    # 1 ファイルに結合してしまうと、どちらを直したのか追えなくなる。
    # `action="extend"` にしてあるのは、`--seed-file a --seed-file b` と
    # 書いたときに **前のファイルが黙って捨てられる**のを防ぐため。
    # nargs="+" だけだと argparse は後勝ちで上書きし、実測で 78 件のつもりが
    # 13 件しか読まれていなかった。エラーも警告も出ず、学習は最後まで走り、
    # 結果だけが静かに嘘になる。
    # default は None にして解析後に埋める(extend は既定値に追記してしまうため)。
    parser.add_argument(
        "--seed-file",
        nargs="+",
        action="extend",
        default=None,
        help="学習データ(JSONL)。スペース区切りでもフラグの繰り返しでも連結する",
    )
    parser.add_argument("--out", default=str(REPO / "train" / "outputs" / "jarvis-v0"))
    # 既定に余裕を持たせているのは、**道具を足すと全件が一律に伸びる**ため。
    # ツール定義はプレフィックスなので、道具 1 つで全サンプルが数百トークン伸びる。
    # 実測: 道具 6 個で最大 1964 → 8 個で最大 2234。
    parser.add_argument("--max-seq", type=int, default=3072)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    # **学習ばらつきを測る唯一の手段。** 42 をハードコードしていたので、
    # 「同じ設定で焼き直す」ことはできても**別のサンプルを引くことができなかった**。
    # 記録済みの ±3 は 65 件・道具 8 個時代に v2 と v12 で 1 度測ったきりで、
    # その後の版はすべて **1 焼き**の数字である。
    # 版どうしの差がばらつきなのか本物なのかは、これを振らないと判定できない。
    parser.add_argument("--seed", type=int, default=42,
                        help="学習の乱数種。振って焼き直すとばらつきの帯が測れる")
    parser.add_argument(
        "--profile", choices=("home", "code"), default="home",
        help="焼く相手。home=家事の道具11個、code=コードの道具6個。"
             "**推論時と揃っていないと効果が測れない**",
    )
    parser.add_argument("--dry-run", action="store_true", help="描画だけ見て学習しない")
    args = parser.parse_args()
    # **道具と SYSTEM を先に確定させる。** 以降の描画も長さ検査もこれに依存する。
    set_profile(args.profile)
    print(f"プロファイル: {args.profile}(道具 {len(_ACTIVE_TOOLS)} 個)")

    # **VRAM を走らせる前に見る。** 足りないまま始めると 12 分後に落ちる。
    free = free_vram_mib()
    if free is not None and free < REQUIRED_FREE_VRAM_MIB:
        print(f"VRAM の空き {free} MiB (目安 {REQUIRED_FREE_VRAM_MIB} MiB)")
        free_ollama_vram()
        free = free_vram_mib()
        print(f"外したあとの空き {free} MiB")
        if free is not None and free < REQUIRED_FREE_VRAM_MIB:
            print("VRAM が足りない。他のプロセスを止めること。", file=sys.stderr)
            return 3

    if args.seed_file is None:
        args.seed_file = [str(REPO / "train" / "data" / "seed_v0.jsonl")]

    rows: list[dict] = []
    sources: dict[str, int] = {}
    for name in args.seed_file:
        path = pathlib.Path(name)
        loaded = load_seed(path)
        sources[path.name] = len(loaded)
        rows.extend(loaded)

    counts: dict[str, int] = {}
    for row in rows:
        counts[row.get("category", "?")] = counts.get(row.get("category", "?"), 0) + 1
    print(f"学習データ {len(rows)} 件  persona={PERSONA_VERSION}")
    print("  出典: " + " / ".join(f"{k} {v}" for k, v in sources.items()))
    print("  区分: " + " / ".join(f"{k} {v}" for k, v in sorted(counts.items())))

    # 汚染の最終確認。生成器側でも弾いているが、手書きの seed を編集したときに
    # すり抜けうるので学習の直前にもう一度見る。ここを通さずに焼くと、
    # 学習後の 70 問の数字が丸ごと無意味になる。
    _assert_not_contaminated(rows)

    from unsloth import FastLanguageModel

    model, processor = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq,
        load_in_4bit=True,
        dtype=None,
    )
    tokenizer = getattr(processor, "tokenizer", processor)

    # tools を必ず渡す。推論時のプロンプトには常にツール定義が入るため、
    # ここで渡さないと学習と推論でプロンプトが別物になる。
    #
    # 実測(2026-08-24): tools なしで学習した jarvis-v0 を tools ありで評価したところ、
    #   総合     36/70 -> 25/70
    #   tool一致 54/70 -> 31/70
    #   平均文数 2.20 -> 4.10(短くするための学習なのに長くなった)
    # と base より大幅に悪化した。学習 491 tok に対し推論 1,852 tok で、
    # system と user の間に 1,361 tok のツール定義が挿入されるため分布外になる。
    #
    # tools を入れるとデータ 1 件が約 1,900 tok になる。max_seq は 2048 以上が要る。
    texts = [
        tokenizer.apply_chat_template(
            to_messages(row), tools=profile_of(row)[1], tokenize=False)
        for row in rows
    ]

    # **切り詰めは黙って起きる。** SFTTrainer は max_length を超えた分を落とすが
    # 警告を出さない。落ちるのは末尾、つまり学習したい応答そのものなので、
    # ラベルが全部マスクされて「損失は下がるのに何も学んでいない」状態になる。
    # 実際に一度やらかしており(jarvis-v0 が base 36/70 に対し 25/70)、
    # 数字が悪いことでしか気づけなかった。焼く前に止める。
    lengths = [len(tokenizer(text)["input_ids"]) for text in texts]
    over = [n for n in lengths if n > args.max_seq]
    if over:
        raise SystemExit(
            f"max_seq {args.max_seq} を超えるサンプルが {len(over)}/{len(lengths)} 件ある"
            f"(最大 {max(lengths)})。\n"
            "このまま焼くと末尾が黙って切り詰められ、学習したい応答が丸ごと消える。\n"
            f"--max-seq {((max(lengths) + 255) // 256) * 256} 以上を指定すること。\n"
            "道具を足すとツール定義の分だけ全件が一律に伸びるので、"
            "道具構成を変えたら必ずここを見直す。"
        )
    print(f"  トークン長: 最小 {min(lengths)} / 中央 {sorted(lengths)[len(lengths)//2]} "
          f"/ 最大 {max(lengths)} (上限 {args.max_seq})")

    if args.dry_run:
        print("\n=== 描画例(通常の会話)===")
        print(texts[0][-400:])
        tool_rows = [i for i, r in enumerate(rows) if len(r["messages"]) > 2]
        if tool_rows:
            print("\n=== 描画例(ツール往復)===")
            print(texts[tool_rows[0]][-700:])
        return 0

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth.chat_templates import train_on_responses_only

    trainer = SFTTrainer(
        model=model,
        train_dataset=Dataset.from_dict({"text": texts}),
        args=SFTConfig(
            # max_length はモデルの max_seq_length とは別物で、既定は 1024。
            # 揃えないと応答マーカーごと切り詰められ、train_on_responses_only が
            # ラベルを全部 -100 にして停止する(実測)。
            max_length=args.max_seq,
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            warmup_steps=2,
            seed=args.seed,
            output_dir=str(pathlib.Path(args.out) / "checkpoints"),
            report_to="none",
            bf16=True,
            save_strategy="no",
        ),
    )

    # user 発話まで loss に含めると、モデルがユーザーの話し方を真似たり
    # マルチターンで自問自答したりする。run 1 から必須の設定。
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    print(f"\n=== 学習開始 (rank {args.rank} / lr {args.lr} / {args.epochs} epochs) ===")
    before = vram()
    started = time.perf_counter()
    result = trainer.train()
    elapsed = time.perf_counter() - started
    print(f"\n=== 完了 ===")
    print(f"  時間 {elapsed:.0f}s / VRAM {vram()} MiB (学習前 {before})")
    print(f"  最終 loss {result.training_loss:.4f}")

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    processor.save_pretrained(str(out))
    (out / "train_meta.json").write_text(
        json.dumps(
            {
                "base_model": args.model,
                "persona_version": PERSONA_VERSION,
                "examples": len(rows),
                "sources": sources,
                "categories": counts,
                "rank": args.rank,
                "lr": args.lr,
                "epochs": args.epochs,
                "max_seq": args.max_seq,
                "batch": args.batch,
                "grad_accum": args.grad_accum,
                # 種を残さないと「同じ設定の別サンプル」を後から識別できない。
                "seed": args.seed,
                "final_loss": result.training_loss,
                "train_seconds": round(elapsed, 1),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  保存先 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
