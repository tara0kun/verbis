"""Verbis — 日本語音声アシスタントのコアパッケージ。

B0(計測フェーズ)では学習前のベースラインを取ることだけが目的なので、
ここには実処理を置かない。

サブモジュール(`persona` / `tools` / `client`)をここで re-export しないのは、
各ファイルが並行して書かれている間も
`import jarvis.tools` が兄弟モジュールの完成状態に依存しないようにするため。
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
