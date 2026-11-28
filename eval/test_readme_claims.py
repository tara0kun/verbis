"""README が主張していることが、実際にそうなっているかを確かめる。

なぜ要るか
----------
**書いた決まりが守られていないのが、このリポジトリで繰り返した失敗の型。**

  「境界は LoRA ではなくスキーマ側の責務とする」と tools.py 冒頭に書きながら、
  学習データ(refuse)で 2 回直そうとして失敗した

  「数字には道具の構成を添える」と決めながら、8 個構成の数字を
  11 個構成の推奨として README に載せていた

文書と実態がずれると、次に読んだ人(自分を含む)がその文書を根拠に判断する。
**主張は機械で確かめられる形にしておく。**
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from jarvis import tools as tool_mod  # noqa: E402

README = (REPO / "README.md").read_text(encoding="utf-8")


def test_推奨モデルの節が道具数を明記している() -> None:
    """道具数の無い成績表は比較に使えない。"""
    heading = next(
        (line for line in README.splitlines() if line.startswith("### どの版を使うか")),
        "",
    )
    assert heading, "推奨モデルの節が見つからない"
    assert "道具" in heading and re.search(r"\d+\s*個", heading), heading


def test_明記された道具数が実際と一致する() -> None:
    """**README が 11 個と書いているなら本当に 11 個であること。**

    ここがずれたまま放置されるのが元の失敗。
    """
    heading = next(
        line for line in README.splitlines() if line.startswith("### どの版を使うか")
    )
    claimed = int(re.search(r"(\d+)\s*個", heading).group(1))
    assert claimed == len(tool_mod.TOOLS), (
        f"README は道具 {claimed} 個と書いているが実際は {len(tool_mod.TOOLS)} 個"
    )


def _recommended_model() -> str:
    """README が推している版の名前を、推奨の節から読む。

    **版の名前をここに書かない。** 書くと推奨を変えるたびにテストが落ち、
    「テストが落ちたから直す」で片方だけ直る事故が起きる。
    README の中で主張どうしが一致していることだけを確かめる。
    """
    index = README.index("### どの版を使うか")
    block = README[index:index + 600]
    hit = re.search(r"\*\*`(jarvis-[\w.-]+)`\s*を推す", block)
    assert hit, "推奨の節に「**`名前` を推す**」の行が無い"
    return hit.group(1)


def test_推奨モデルの起動コマンドが載っている() -> None:
    """**推している版と、載っている起動コマンドが一致すること。**

    片方だけ書き換える事故を止める。実際 2026-09-03 に推奨を v11 -> v18 に
    変えたとき、このテストが起動コマンドの取り残しを捕まえた。
    """
    model = _recommended_model()
    assert f"python -m jarvis.cli --model {model}" in README, (
        f"README は {model} を推しているが、その起動コマンドが載っていない"
    )


def test_推奨モデルの成績表に推奨版の列がある() -> None:
    """推している版の数字が、推奨の節の表に載っていること。"""
    model = _recommended_model()
    index = README.index("### どの版を使うか")
    block = README[index:index + 1600]
    assert model.removeprefix("jarvis-") in block, (
        f"推奨の節の表に {model} の列が無い"
    )


def test_古い成績表に比較できない旨が書いてある() -> None:
    """道具数の違う過去の数字を、そのまま比べさせないため。"""
    for heading in ("### 自作モデルの成績", "## B0 実測ベースライン"):
        index = README.index(heading)
        block = README[index:index + 400]
        assert re.search(r"\d+\s*個", block), f"{heading} に道具数が無い"


def test_決まりの節がある() -> None:
    assert "### 数字には必ず道具の構成を添える" in README


def test_学習コマンドに制御文字が混ざっていない() -> None:
    r"""**バックスラッシュが実際の制御バイトに化けていないこと。**

    2026-09-03 に heredoc 経由で README を書き換えたとき、`\t` `\b` `\n` が
    TAB(0x09)/ BACKSPACE(0x08)/ 改行(0x0A)になり、
    **推奨版を焼く唯一の手順がコピーしても動かない状態**になっていた
    (2026-09-05 に発覚)。スクリプト名と 8 ファイル中 5 本のパスが壊れていた。
    """
    bad = [
        (i + 1, repr(line))
        for i, line in enumerate(README.splitlines())
        if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", line)
    ]
    assert not bad, f"制御文字が混ざっている: {bad}"


def test_学習コマンドのファイルが実在し件数が推奨版と一致する() -> None:
    """**README のコマンドをコピーすれば推奨版が焼けること。**

    パスを手で書き写して検証しない。書き写すと同じエスケープの罠を踏む
    (このセッションで 2 回踏んだ)。**README のテキストから抜き出して**確かめる。
    """
    if not (REPO / "train" / "data").is_dir():
        pytest.skip("学習データの実ファイルは公開版に含まれない")
    block = re.search(r"--seed-file(.*?)--epochs", README, re.S)
    assert block, "README に --seed-file のブロックが無い"
    dvar = re.search(r'\$D\s*=\s*"([^"]+)"', README)
    assert dvar, "$D の定義が無い"

    paths = [p.replace("$D", dvar.group(1))
             for p in re.findall(r'"(\$D[^"]+\.jsonl)"', block.group(1))]
    assert paths, "--seed-file にファイルが並んでいない"

    total = 0
    for rel in paths:
        # README は PowerShell のコマンドなので区切りが "\\"。Linux でも同じファイルを指すように分解する
        path = REPO.joinpath(*pathlib.PureWindowsPath(rel).parts)
        assert path.is_file(), f"README が指すファイルが無い: {rel}"
        total += sum(1 for line in path.open(encoding="utf-8") if line.strip())

    meta_path = REPO / "train" / "outputs" / _recommended_model() / "train_meta.json"
    if not meta_path.is_file():
        pytest.skip(f"{_recommended_model()} のアダプタが手元に無い")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert total == meta["examples"], (
        f"README の合計 {total} 件が {_recommended_model()} の {meta['examples']} 件と違う"
    )
    epochs = re.search(r"--epochs\s+(\d+)", README)
    assert epochs and int(epochs.group(1)) == meta["epochs"], (
        f"README の epochs {epochs.group(1) if epochs else '?'} が "
        f"メタの {meta['epochs']} と違う"
    )


# --------------------------------------------------------------------------
# リポジトリ構成の表が実態とずれていないこと
#
# 2026-09-08 に直すまで、`jarvis/` の欄には 7 ファイルしか載っていなかった。
# 実際には 21 ある。**載っていないものは、無いのと同じ**になる。
# 実際に `memory.forget()` は実装済みなのにどこからも呼ばれていなかったし、
# `--dev` の存在も忘れられていた。
# --------------------------------------------------------------------------

def _structure_block() -> str:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    start = text.index("## リポジトリ構成")
    end = text.index("## インターフェース契約")
    return text[start:end]


def test_every_jarvis_module_is_listed():
    """`jarvis/*.py` が全部、構成表に名前を持っていること。"""
    block = _structure_block()
    missing = [
        path.name
        for path in sorted((REPO / "jarvis").glob("*.py"))
        if path.name != "__init__.py" and path.name not in block
    ]
    assert not missing, f"構成表に載っていない: {missing}"


def test_every_doc_is_listed():
    """`docs/*.md` も同じ。読まれない文書は無いのと同じ。"""
    block = _structure_block()
    missing = [
        path.name for path in sorted((REPO / "docs").glob("*.md"))
        if path.name not in block
    ]
    assert not missing, f"構成表に載っていない: {missing}"


def test_no_ghost_modules_in_the_structure_table():
    """**逆向きも見る。** 消したファイルが表に残っていないこと。"""
    block = _structure_block()
    real = {p.name for p in (REPO / "jarvis").glob("*.py")}
    # docs/ や train/ の .py も同じ書式で並ぶので、jarvis の欄だけを見る
    jarvis_part = block[block.index("jarvis/"):block.index("docs/")]
    listed = {
        line.strip().split(" ")[0]
        for line in jarvis_part.splitlines()
        if line.strip().endswith(".py") or ".py " in line
    }
    listed = {name for name in listed if name.endswith(".py")}
    ghosts = sorted(listed - real)
    assert not ghosts, f"実在しないのに表に載っている: {ghosts}"
