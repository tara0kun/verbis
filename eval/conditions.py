"""計測条件を 1 行ぶんの辞書にして返す。CSV の各行に添える。

なぜ要るか
----------
**数字だけ残しても、後から比較できない。**

2026-09-06 に実際に困った。README の推奨表にある `base` の数字が
道具 8 個時代のものか 11 個時代のものか、CSV から判別できなかった。
道具の数は成績を動かす(2026-09-04 の道具税の実測)ので、
**構成の違う数字を並べると、モデルの差を見ているつもりで別のものを見る。**

`bench/results/*.env.txt` には最初から環境の指紋が付いていたのに、
`eval/results/*.csv` には無かった。同じものを両方に付ける。

何を残すか
----------
**後から変わりうるもので、成績を動かすもの**だけ。

    model               どの版か
    ollama_version      推論側が変われば数字も変わる
    tools_count         道具税がある以上、これが違えば比較できない
    system_prompt_chars 人格を差し替えたときに気づけるように
    measured_at         いつ測ったか

GPU 名やドライバまでは入れない。行ごとに繰り返すには長すぎるし、
`bench/results/*.env.txt` に既にある。
"""

from __future__ import annotations

import datetime as dt
import functools
import pathlib
import subprocess
import sys
from typing import Any

REPO = pathlib.Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

__all__ = ["conditions", "ollama_version"]


@functools.lru_cache(maxsize=1)
def ollama_version() -> str:
    """Ollama の版。取れなければ `unknown`。

    **取れなかったことと、取れて空だったことを混ぜない。**
    1 回の計測で何十回も呼ばれるのでキャッシュする。
    """
    try:
        proc = subprocess.run(
            ["ollama", "--version"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if proc.returncode != 0:
        return "unknown"
    text = (proc.stdout or "").replace("ollama version is ", "").strip()
    return text.splitlines()[0].strip() if text else "unknown"


def conditions(
    model: str,
    *,
    tools: list[dict] | None = None,
    system: str | None = None,
) -> dict[str, Any]:
    """CSV の各行に添える計測条件。

    Args:
        model: 測った版。
        tools: 渡した道具。省略時は家事の `jarvis.tools.TOOLS`。
            **コード作業を測るなら `codeagent.AGENT_TOOLS` を明示すること。**
        system: 渡した SYSTEM。省略時は `jarvis.persona.SYSTEM_PROMPT`。

    Returns:
        そのまま行に `**` で混ぜられる辞書。
    """
    if tools is None or system is None:
        from jarvis.persona import SYSTEM_PROMPT
        from jarvis.tools import TOOLS

        tools = TOOLS if tools is None else tools
        system = SYSTEM_PROMPT if system is None else system
    return {
        "model": model,
        "ollama_version": ollama_version(),
        "tools_count": len(tools),
        "system_prompt_chars": len(system),
        "measured_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
