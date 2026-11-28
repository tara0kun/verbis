"""コード担当の頭脳。ローカルとクラウドを差し替えられるようにする。

既定はローカル。クラウドは要らない
----------------------------------
当初 `qwen2.5-coder:7b` で失敗し「実用にはクラウドが要る」と結論したが、
**それは誤りだった**。真因はローカルかどうかではなく、モデル選択だった。

| モデル | エージェント動作 | 結果 |
|---|---|---|
| `qwen2.5-coder:7b`(コード特化・7B) | tool calling 非対応。`role=tool` を理解できず `<tool_response>` を echo | **失敗** |
| `qwen3.5:4b`(汎用・4B) | ネイティブ tool calling。ループが正しく回る | **成功** |

小さく、コード特化でもない `qwen3.5:4b` のほうが上だった。
**この用途ではコード能力よりエージェント能力が効く。**

実測(2026-08-24、いずれも数秒・ローカルのみ):

    課題1 割引計算の誤り        4手で成功。price * percent -> price * (100 - percent)
    課題2 会員条件の欠落(複数分岐) 5手で成功。仕様を知るためテストファイルも読んだ

`qwen2.5-coder:7b` は置換が失敗しているのに「修正し、テストが通った」と
嘘の成功報告をした。`codeagent` 側に編集の成否を追跡する防御を入れてあるのは
その名残で、どの頭脳を使う場合でも効く。

クラウドはいつ要るか
--------------------
`ClaudeBackend` は残してあるが、既定では使わない。

当初ここには「大規模な設計変更・複数ファイルにまたがるリファクタリング・
原因が自明でないバグの調査には届かない」と書いていた。**これも誤りだった。**
12 課題の課題セット(`sandbox/_tasks/`)で実測したところ、

    PASS 9/12。原因が自明でないバグの調査は 5/5 で全問通った。

届かなかった 3 件の原因は規模ではなく道具側の欠落だった
(`write_file` が無い / `dev_find` がメタ文字で落ちる /
テスト未通過でも `finish` を受け付ける)。いずれもローカルのまま直せたし、
**クラウドに替えても消えない種類の問題だった。**

そのため逃げ道の位置づけは「規模が大きいとき」ではなく、
「道具を直しても解けない個別の難問に当たったとき」に改める。

**使えば課金が発生し、対象のソースが外部に送られる。** 承知の上で選ぶこと。

役割分担
--------
音声・人格・記憶・日常の道具はすべてローカル。
クラウドを選んだ場合に外に出るのは `dev_code_task` のコード作業だけ。
"""

from __future__ import annotations

import os
from typing import Any

__all__ = ["ClaudeBackend", "describe_backends", "make_backend"]

#: 既定のモデル。コード作業は難度が高いので上位モデルを使う。
DEFAULT_CLAUDE_MODEL = "claude-opus-5"


class ClaudeBackend:
    """Claude API をコード担当の頭脳にする。

    `codeagent` のループは Ollama 形式のレスポンスを前提にしているので、
    ここで Claude の応答をその形に変換して吸収する。
    こうしておくとループ側は頭脳の違いを知らずに済む。

    費用が発生する。呼び出しごとに課金されることを利用者が理解していること。
    """

    def __init__(
        self,
        model: str = DEFAULT_CLAUDE_MODEL,
        max_tokens: int = 16000,
        api_key: str | None = None,
    ) -> None:
        self.name = model
        self.model = model
        self.max_tokens = max_tokens
        self._api_key = api_key
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError(
                "anthropic パッケージが入っていない。pip install anthropic を実行すること"
            ) from exc

        # api_key を明示しない場合、SDK が環境変数や ant のプロファイルから解決する。
        # ANTHROPIC_API_KEY が未設定でも認証済みなら動く。
        self._client = anthropic.Anthropic(api_key=self._api_key) if self._api_key else anthropic.Anthropic()
        return self._client

    @staticmethod
    def _to_claude_tools(tools: list[dict]) -> list[dict]:
        """Ollama 形式のツール定義を Claude 形式に変換する。

        Ollama: {"type": "function", "function": {"name", "description", "parameters"}}
        Claude: {"name", "description", "input_schema"}
        """
        converted = []
        for tool in tools:
            fn = tool.get("function", tool)
            converted.append(
                {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        return converted

    @staticmethod
    def _to_claude_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict]]:
        """Ollama 形式の messages を (system, messages) に分解して変換する。

        Claude は system を messages と別に受け取る。
        また tool 結果は user ロールの tool_result ブロックとして渡す。
        """
        system_parts: list[str] = []
        out: list[dict] = []

        for msg in messages:
            role = msg.get("role")
            if role == "system":
                system_parts.append(str(msg.get("content") or ""))
                continue

            if role == "tool":
                # 直前の assistant の tool_use に対応する結果として返す。
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.get("tool_use_id") or _fallback_id(msg),
                                "content": str(msg.get("content") or ""),
                            }
                        ],
                    }
                )
                continue

            if role == "assistant" and msg.get("tool_calls"):
                blocks: list[dict] = []
                text = (msg.get("content") or "").strip()
                if text:
                    blocks.append({"type": "text", "text": text})
                for call in msg["tool_calls"]:
                    fn = call.get("function") or {}
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call.get("id") or _fallback_id(fn),
                            "name": fn.get("name"),
                            "input": fn.get("arguments") or {},
                        }
                    )
                out.append({"role": "assistant", "content": blocks})
                continue

            out.append({"role": role or "user", "content": str(msg.get("content") or "")})

        return "\n\n".join(system_parts), out

    def complete(self, messages: list[dict[str, Any]], tools: list[dict]) -> dict[str, Any]:
        """Claude を 1 回呼び、Ollama 形式に変換したレスポンスを返す。"""
        client = self._get_client()
        system, claude_messages = self._to_claude_messages(messages)

        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system or None,
            messages=claude_messages,
            tools=self._to_claude_tools(tools),
            thinking={"type": "adaptive"},
        )

        text_parts: list[str] = []
        tool_calls: list[dict] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    {
                        "id": block.id,
                        "function": {"name": block.name, "arguments": dict(block.input or {})},
                    }
                )

        message: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {"message": message, "stop_reason": response.stop_reason}


def _fallback_id(source: Any) -> str:
    """tool_use_id が無い場合の代替。ローカル経由の履歴には id が付かない。"""
    name = ""
    if isinstance(source, dict):
        name = str(source.get("tool_name") or source.get("name") or "")
    return f"call_{abs(hash(name)) % 10**8}"


def make_backend(kind: str = "local", **kwargs: Any) -> Any:
    """名前でバックエンドを作る。

    Args:
        kind: "local" ならローカルの Ollama、"claude" ならクラウド。
        **kwargs: バックエンドの引数。

    Returns:
        CodeBackend を満たすオブジェクト。
    """
    from jarvis.codeagent import LocalOllamaBackend

    if kind == "local":
        return LocalOllamaBackend(**kwargs)
    if kind == "claude":
        return ClaudeBackend(**kwargs)
    raise ValueError(f"不明なバックエンド: {kind}")


def describe_backends() -> str:
    """選択肢と取引条件を人間に説明する。"""
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    key_state = "環境変数にあり" if has_key else "未設定"
    return (
        "コード担当の頭脳:\n"
        "  local (既定) … qwen3.5:4b。無料・オフライン・数秒で終わる。\n"
        "                 実測で割引計算の誤りと複数分岐の条件追加を修正できた。\n"
        "                 コード特化の qwen2.5-coder:7b はより大きいのに\n"
        "                 エージェント動作で壊れたため、こちらを既定にしている。\n"
        "  claude       … Claude API。ローカルで届かない規模の作業用の逃げ道。\n"
        f"                 課金と外部送信を伴う。APIキー: {key_state}\n"
    )
