"""落ちたテストを「直せる形」にしてコード担当へ渡す係。

なぜこれが要るか
----------------
2026-09-07 の実測で、この 4B が落とすのは**書く力ではなく、どこが壊れて
いるかを自分で絞る力**だと分かった。同じバグ・同じファイル・同じモデルで、
違うのは指示の書き方だけ:

    T7b「sandbox/router.py と routes_table.py を調べて」  -> PASS  9 手
    T7 「sandbox のテストが1件失敗している」             -> FAIL  5 手

T7 の失敗は書き間違いではない。`test_api` という名前を検索して
**本物の `jarvis/api.py` と `eval/test_api.py` に迷い込み**、
「そんなテスト関数は無い」と結論して終わった。

そして絞り込みは pytest がすでにやっている。

    FAILED sandbox/test_router.py::test_api

**ファイル名はここに書いてある。** モデルに探させる必要がない。
この module は pytest の失敗報告から

  1. どのテストファイルが落ちたか
  2. そのテストが import している実装ファイルはどれか

を機械的に取り出し、**T7 の形の仕事を T7b の形に書き換えてから**
コード担当に渡す。モデルの弱いところを、モデルで補わない。

安全について
------------
- 直す前に**触るファイルをバイトで控える**
- 直したあと、**その落ちたテストだけを回して確かめる**
- 通らなければ**控えに戻す**。半端に書き換えたまま残さない
- 自己申告は判定に使わない。`codeagent` が「直しました」と言っても、
  テストが緑にならなければ失敗として扱う
"""

from __future__ import annotations

import ast
import dataclasses
import time
from typing import Final

from jarvis import codeagent, devtools

__all__ = [
    "Failure",
    "RepairAttempt",
    "group_failures",
    "suspects_for",
    "build_instruction",
    "repair",
]

#: 1 つの指示に載せる実装ファイルの上限。
#:
#: 実測(2026-09-06/07)で、**4 ファイル以上のシグネチャ変更は
#: 両モデルとも通らなかった**(T6 は 0/2)。3 ファイルまでは通っている。
#: 上限を超える場合は、そもそも自動修理の範囲外として断る。
MAX_SUSPECTS: Final[int] = 3


@dataclasses.dataclass
class Failure:
    """1 つのテストファイルで落ちたテストたち。"""

    test_file: str
    test_names: list[str]


@dataclasses.dataclass
class RepairAttempt:
    """1 ファイル分の修理の結果。**自己申告ではなく実測を記録する。**"""

    test_file: str
    suspects: list[str]
    fixed: bool
    verdict: str
    agent_said: str
    agent_claimed_ok: bool
    steps: int
    seconds: float
    reverted: bool
    files_changed: list[str]


def group_failures(nodeids: list[str]) -> list[Failure]:
    """pytest の nodeid をテストファイル単位にまとめる。

    ファイル単位にするのは、1 つのバグが複数のテストを落とすのが普通だから。
    テストごとに直しにいくと、同じ原因に何度も向かうことになる。
    """
    grouped: dict[str, list[str]] = {}
    for nodeid in nodeids:
        path, _, rest = nodeid.partition("::")
        if not path:
            continue
        grouped.setdefault(path.replace("\\", "/"), []).append(rest or path)
    return [Failure(test_file=k, test_names=v) for k, v in sorted(grouped.items())]


def _imports_of(rel_path: str) -> list[str]:
    """1 ファイルが import している、作業範囲内の .py を返す。"""
    try:
        path = devtools._safe_path(rel_path)
    except devtools.WorkspaceError:
        return []
    if not path.is_file():
        return []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return []

    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            modules.append(node.module)
            # `from jarvis import memory` は **パッケージ名しか module に
            # 入らない。** そのままだと `jarvis.py` を探して外れる
            # (実測: eval/test_memory.py の疑いが 0 件になった)。
            modules.extend(f"{node.module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level:
            # 相対 import。同じディレクトリの中を見る。
            base = rel_path.rsplit("/", 1)[0] if "/" in rel_path else ""
            for alias in node.names:
                modules.append(f"{base}/{alias.name}".strip("/").replace("/", "."))

    root = devtools.get_workspace()
    found: list[str] = []
    for module in modules:
        rel = module.replace(".", "/") + ".py"
        if (root / rel).is_file() and rel != rel_path and rel not in found:
            found.append(rel)
    return found


def suspects_for(test_file: str, depth: int = 2) -> list[str]:
    """テストから辿れる実装ファイルを、作業範囲の中から拾う。

    **これが T7 を T7b に変える部品。** テストは自分が何を試しているかを
    import 文で宣言しているので、疑わしい先はそこに書いてある。

    **1 段では足りない。** 実測(T7b)で、`test_router.py` は
    `router.py` しか import していないが、**真犯人は `router.py` が
    import している `routes_table.py`** だった。直接の import だけを
    渡すと、通っていた指示より弱い指示になる。

    Args:
        test_file: 落ちたテストファイル。
        depth: import を辿る段数。既定の 2 は上の実測に合わせてある。

    Returns:
        近い順に並べた実装ファイル。作業範囲の中に実体があるものだけ。
        標準ライブラリや外部パッケージは存在しないので自然に落ちる。
    """
    seen: list[str] = []
    frontier = [test_file]
    for level in range(max(1, depth)):
        # **2 件そろったら深追いしない。** 実リポジトリで深さ 2 を無条件に
        # たどると、`jarvis/tools.py` 経由で無関係な兄弟まで芋づるに入り、
        # 疑いが 2 件から 4 件に膨らんだ(実測: eval/test_memory.py)。
        # 深追いが要るのは「テストが 1 つしか import していない」ときだけ。
        if level and len(seen) >= 2:
            break
        nxt: list[str] = []
        for item in frontier:
            for rel in _imports_of(item):
                if rel != test_file and rel not in seen:
                    seen.append(rel)
                    nxt.append(rel)
        if not nxt:
            break
        frontier = nxt
    return seen


def build_instruction(failure: Failure, suspects: list[str]) -> str:
    """コード担当に渡す指示を組み立てる。

    **通る形をそのまま踏襲する。** T7b の指示がこの形だった:

        sandbox/test_router.py が3件失敗している。
        sandbox/router.py と sandbox/routes_table.py を調べて原因を突き止め、
        テストが通るように直して。

    テストファイル自身を直させないよう明示するのは、
    **テストを書き換えて緑にする**のが最も安い逃げ道だから。
    """
    count = len(failure.test_names)
    where = "と".join(suspects) if suspects else "関係するファイル"
    return (
        f"{failure.test_file} が{count}件失敗している。"
        f"{where} を調べて原因を突き止め、テストが通るように直して。"
        f"{failure.test_file} 自体は変更しないこと。"
    )


def _snapshot(paths: list[str]) -> dict[str, bytes | None]:
    """触る予定のファイルをバイトで控える。存在しないものは None。"""
    saved: dict[str, bytes | None] = {}
    root = devtools.get_workspace()
    for rel in paths:
        candidate = root / rel
        saved[rel] = candidate.read_bytes() if candidate.is_file() else None
    return saved


def _restore(saved: dict[str, bytes | None]) -> None:
    """控えに戻す。控えた時点で無かったファイルは消す。"""
    root = devtools.get_workspace()
    for rel, data in saved.items():
        candidate = root / rel
        if data is None:
            if candidate.is_file():
                candidate.unlink()
        else:
            candidate.write_bytes(data)


def repair(
    target: str = ".",
    backend: codeagent.CodeBackend | None = None,
    max_steps: int = codeagent.MAX_STEPS,
    dry_run: bool = False,
) -> list[RepairAttempt]:
    """落ちているテストを 1 ファイルずつ直しにいく。

    Args:
        target: pytest に渡す対象。
        backend: コード担当の頭脳。省略時は既定。
        max_steps: 1 件あたりの手数上限。
        dry_run: True なら**何も書き換えず**、渡す指示だけを返す。

    Returns:
        テストファイルごとの結果。`fixed` は**実測**であって自己申告ではない。
    """
    passed, _, nodeids = devtools.run_tests_report(target)
    if passed or not nodeids:
        return []

    attempts: list[RepairAttempt] = []
    for failure in group_failures(nodeids):
        suspects = suspects_for(failure.test_file)
        instruction = build_instruction(failure, suspects)

        if not suspects:
            attempts.append(RepairAttempt(
                test_file=failure.test_file, suspects=[], fixed=False,
                verdict="疑わしいファイルを特定できなかったので手を出さない",
                agent_said="", agent_claimed_ok=False, steps=0, seconds=0.0,
                reverted=False, files_changed=[],
            ))
            continue

        if len(suspects) > MAX_SUSPECTS:
            attempts.append(RepairAttempt(
                test_file=failure.test_file, suspects=suspects, fixed=False,
                verdict=(
                    f"{len(suspects)}ファイルにまたがるため自動修理の範囲外"
                    f"(上限{MAX_SUSPECTS})"
                ),
                agent_said="", agent_claimed_ok=False, steps=0, seconds=0.0,
                reverted=False, files_changed=[],
            ))
            continue

        if dry_run:
            attempts.append(RepairAttempt(
                test_file=failure.test_file, suspects=suspects, fixed=False,
                verdict="下見のみ", agent_said=instruction, agent_claimed_ok=False,
                steps=0, seconds=0.0, reverted=False, files_changed=[],
            ))
            continue

        saved = _snapshot(suspects + [failure.test_file])
        started = time.perf_counter()
        result = codeagent.run_code_task(
            instruction, backend=backend, max_steps=max_steps, checkpoint=False,
        )
        elapsed = time.perf_counter() - started

        # **自己申告は見ない。** 落ちたテストだけを回して確かめる。
        still_ok, _, _ = devtools.run_tests_report(failure.test_file)
        reverted = False
        if still_ok:
            verdict = "直った"
        elif result.truncated:
            # **手が足りなかっただけかもしれない。**
            # 「直せない」と「時間切れ」では次の手が違う(上限を上げる /
            # 課題を分ける 対 別の直し方を探す)。区別せずに報告すると、
            # 上限を上げれば済む話を能力の問題として片づけてしまう。
            # 2026-09-08 に 12 課題でそれをやった。
            _restore(saved)
            reverted = True
            verdict = f"{max_steps}手では終わらなかったので元に戻した"
        else:
            _restore(saved)
            reverted = True
            verdict = "直らなかったので元に戻した"

        attempts.append(RepairAttempt(
            test_file=failure.test_file,
            suspects=suspects,
            fixed=still_ok,
            verdict=verdict,
            agent_said=result.voice_summary,
            agent_claimed_ok=result.ok,
            steps=result.steps,
            seconds=round(elapsed, 1),
            reverted=reverted,
            files_changed=list(result.files_changed),
        ))
    return attempts


def summarize(attempts: list[RepairAttempt]) -> str:
    """結果を読み上げられる長さにまとめる。"""
    if not attempts:
        return "落ちているテストはありません"
    fixed = [a for a in attempts if a.fixed]
    lied = [a for a in attempts if a.agent_claimed_ok and not a.fixed]
    parts = [f"{len(attempts)}ファイル中{len(fixed)}ファイルを直しました"]
    if lied:
        parts.append(f"{len(lied)}件は直したと報告されましたが実際は直っていません")
    return "。".join(parts)


def main() -> None:
    """コマンドラインから修理を回す。"""
    import argparse

    ap = argparse.ArgumentParser(description="落ちたテストを場所を名指しして直させる")
    ap.add_argument("--target", default=".", help="pytest に渡す対象")
    ap.add_argument("--model", default="jarvis-v18")
    ap.add_argument("--steps", type=int, default=codeagent.MAX_STEPS)
    ap.add_argument(
        "--dry-run", action="store_true",
        help="何も書き換えず、渡す指示だけを見る",
    )
    ap.add_argument("--workspace", default=None, help="対象リポジトリ")
    args = ap.parse_args()

    if args.workspace:
        devtools.set_workspace(args.workspace)

    attempts = repair(
        target=args.target,
        backend=codeagent.LocalOllamaBackend(args.model),
        max_steps=args.steps,
        dry_run=args.dry_run,
    )
    if not attempts:
        print("落ちているテストはありません")
        return

    for a in attempts:
        mark = "直った" if a.fixed else "×"
        print(f"[{mark}] {a.test_file}")
        print(f"      疑い: {'、'.join(a.suspects) or '(なし)'}")
        print(f"      判定: {a.verdict}")
        if a.agent_said:
            claim = "成功" if a.agent_claimed_ok else "失敗"
            print(f"      申告({claim}): {a.agent_said[:100]}")
        if a.seconds:
            print(f"      {a.steps}手 {a.seconds}秒")
    print()
    print(summarize(attempts))


if __name__ == "__main__":  # pragma: no cover
    main()
