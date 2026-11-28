"""eval 配下の pytest 共通設定。

やることは 4 つ。
  1. リポジトリルートを sys.path に載せる(pytest は eval/ しか載せないので jarvis が見えない)
  2. --model / --ollama-host / --golden を CLI から渡せるようにする
  3. Ollama が起動していない、モデルが pull されていない、golden set が無い場合は skip する
  4. **学習や計測が走っている間は `live` を飛ばす**

golden set の読み込みをここで持っているのは、パラメータ化が collection 時に走るため。
collection の時点で jarvis や harness を import すると、それらが未実装なだけで
純関数テストごと collection エラーになる。ここは標準ライブラリだけで完結させる。
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pytest

_EVAL_DIR = Path(__file__).resolve().parent
_ROOT = _EVAL_DIR.parent
for _p in (str(_ROOT), str(_EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_HOST = "http://127.0.0.1:11434"


def pytest_addoption(parser: pytest.Parser) -> None:
    """評価対象を差し替えられるようにする。fine-tune 後のモデルを同じテストで測るため。"""
    parser.addoption("--model", action="store", default=DEFAULT_MODEL, help="評価対象の Ollama モデルタグ")
    parser.addoption("--ollama-host", action="store", default=DEFAULT_HOST, help="Ollama のホスト")
    parser.addoption(
        "--golden",
        action="store",
        default=str(_EVAL_DIR / "golden_set.jsonl"),
        help="golden set の jsonl",
    )
    # 素のモデルは文数規約を一定割合で破り、強い指示を受けると英語に落ちる。
    # それを 0 にするのが LoRA の仕事なので、B0 では実測値を上限に据えて
    # 悪化だけを検出する。fine-tune 後は必ず下げること。
    parser.addoption(
        "--max-style-gap",
        action="store",
        default="0.20",
        help="文数超過・非日本語として許容する割合(0.0〜1.0)。B0 実測は 10/70 = 0.14",
    )
    # 誤起動は同一入力でも実行文脈で揺れる(B0 実測: 通し実行 9/56、pytest 実行 11/56)。
    # ケース単位で固定すると再現しない失敗になるため、率で見る。
    parser.addoption(
        "--max-false-tool-calls",
        action="store",
        default="0.25",
        help="ツール誤起動として許容する割合(0.0〜1.0)。B0 実測は 9〜11/56 = 0.16〜0.20",
    )
    # 呼ぶべき場面での選択も、誤起動と同じ理由でケース単位にせず率で見る。
    # description を1箇所変えるとプレフィックス全体が動き、無関係なケースの
    # 選択まで変わるため(docs/b0-findings.md 7 節)。
    parser.addoption(
        "--expected-tool-floor",
        action="store",
        default="0.85",
        help="呼ぶべき場面で正しく選ぶ割合の下限(0.0〜1.0)。実測は 14/15 = 0.93",
    )


def _load_cases(config: pytest.Config) -> list[dict[str, Any]]:
    """golden set を最小限の正規化だけして読む。読めなければ空リスト。"""
    path = Path(config.getoption("--golden"))
    if not path.exists():
        return []
    cases: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(raw, dict) or "user" not in raw:
            continue
        expect = raw.get("expect") or {}
        cases.append(
            {
                "id": str(raw.get("id", "")),
                "category": str(raw.get("category", "")),
                "user": str(raw["user"]),
                "expect": {
                    "tool": expect.get("tool") or None,
                    "must_include": list(expect.get("must_include") or []),
                    "must_not_include": list(expect.get("must_not_include") or []),
                    "max_sentences": int(expect.get("max_sentences") or 3),
                },
                "notes": str(raw.get("notes", "")),
            }
        )
    return cases


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """ツールを呼ぶべきケースをケース単位でパラメータ化する。

    どの id が落ちたかを個別に見たいので、ここは率ではなく 1 ケース 1 テストにする。
    逆に「呼んではいけない」側は実行文脈で揺れるため率で見る(test_tools 参照)。
    """
    if "tool_case" in metafunc.fixturenames:
        positive = [c for c in _load_cases(metafunc.config) if c["expect"]["tool"]]
        metafunc.parametrize("tool_case", positive, ids=[c["id"] for c in positive])


@pytest.fixture(scope="session")
def model_name(request: pytest.FixtureRequest) -> str:
    """--model の値。Ollama の生死は見ない。"""
    return str(request.config.getoption("--model"))


@pytest.fixture(scope="session")
def ollama_host(request: pytest.FixtureRequest) -> str:
    """--ollama-host の値。"""
    return str(request.config.getoption("--ollama-host"))


@pytest.fixture(scope="session")
def available_models(ollama_host: str) -> list[str]:
    """Ollama に pull 済みのモデルタグ一覧。サーバが落ちていれば空リスト。"""
    try:
        with urllib.request.urlopen(f"{ollama_host}/api/tags", timeout=5) as res:  # noqa: S310
            payload = json.loads(res.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError, TimeoutError):
        return []
    return [str(m.get("name") or m.get("model")) for m in payload.get("models", [])]


@pytest.fixture(scope="session")
def live_model(model_name: str, available_models: list[str], ollama_host: str) -> str:
    """実モデルを叩くテスト用。叩けない環境なら skip する。"""
    if not available_models:
        pytest.skip(f"Ollama に接続できない ({ollama_host})。`ollama serve` を確認すること")
    if model_name not in available_models:
        pytest.skip(f"{model_name} が pull されていない。`ollama pull {model_name}` を実行すること")
    return model_name


@pytest.fixture(scope="session")
def golden_cases(request: pytest.FixtureRequest) -> list[dict[str, Any]]:
    """golden set 全件。ファイルが無ければ skip。"""
    path = Path(request.config.getoption("--golden"))
    if not path.exists():
        pytest.skip(f"golden set が無い: {path}")
    return _load_cases(request.config)


# --------------------------------------------------------------------------
# 計測中は Ollama を叩かない
#
# このリポジトリの運用規則に「計測中は他のプロセスから Ollama を叩かない」と
# あるのに、**機械は何も守っていなかった。** `@pytest.mark.live` は付いて
# いるが `addopts` で除外されないので、`pytest` を打つだけで走る。
#
# 2026-09-08 に実際に踏んだ。学習の最中に全体テストを流し、
# `test_a_expected_tool_call_rate` が 89 秒、`test_b_false_tool_call_rate` が
# 103 秒かかった。GPU を取り合っていた。
#
# 「モデルが常駐している」と「学習が走っている」を区別するために、
# **Ollama 以外のプロセスが GPU を掴んでいるか**を見る。
# 学習(torch)も Whisper もそちらに出る。
# --------------------------------------------------------------------------

def _gpu_is_busy_with_something_else() -> str:
    """Ollama 以外が GPU を使っていれば、その名前を返す。無ければ空。"""
    import subprocess

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=process_name", "--format=csv,noheader"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if proc.returncode != 0:
        return ""
    for line in (proc.stdout or "").splitlines():
        name = line.strip()
        if not name or "ollama" in name.lower():
            continue
        return Path(name).name
    return ""


def pytest_collection_modifyitems(config: Any, items: list[Any]) -> None:  # noqa: ANN401
    """学習や計測の最中は `live` を飛ばす。

    **止めるのではなく飛ばす。** 走らせたいときは
    `pytest -m live` を、GPU が空いてから打てばよい。
    """
    if not any("live" in item.keywords for item in items):
        return
    culprit = _gpu_is_busy_with_something_else()
    if not culprit:
        return
    skip = pytest.mark.skip(
        reason=f"{culprit} が GPU を使用中。計測中に Ollama を叩かない"
    )
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)

#: 差し替える前の本物。localhost だけ通すために取っておく。
_real_urlopen = urllib.request.urlopen


# === 外に出さない (2026-10-20 追加) ====================================
#   **テストが本番へデータを投げた前例がある。** 外へ送る機能を既定で
#   有効にしていた時期、pytest を走らせるたびに本番の宛先へテストデータが
#   飛んでいた(試験の合成データの値から発信源が分かった)。
#   既定を False にして直したが、**それは規律であって機構ではない。**
#
#   止めたいのは「本番に届くこと」で、ソケットそのものではない。
#   **localhost は通す** — `test_web.py` は自前の HTTP サーバを立てて
#   自分に繋ぐので、一律に塞ぐと巻き込む(実際に 8 件落とした)。

#: 通してよい宛先。自分の中だけ。
LOCAL_HOSTS: tuple[str, ...] = ("localhost", "127.0.0.1", "::1", "0.0.0.0")


class _NetworkBlocked(RuntimeError):
    """テストから外に出ようとした。**本番を叩く前に止める。**"""


def _is_local(target: Any) -> bool:  # noqa: ANN401
    """宛先が自分かどうか。**読めなければ外とみなす。**"""
    url = getattr(target, "full_url", None) or target
    if not isinstance(url, str):
        return False
    host = urllib.parse.urlsplit(url).hostname or ""
    return host in LOCAL_HOSTS


@pytest.fixture(autouse=True)
def _no_network(request: Any, monkeypatch: Any) -> None:  # noqa: ANN401
    """`live` 以外のテストから外に出られないようにする。

    差し替えるのは**送受信の入口だけ**。import は通す(モジュールが無いと
    collection ごと落ちる)。localhost は通す。
    """
    if "live" in request.keywords:
        return

    def refuse(target: Any = None, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        if target is not None and _is_local(target):
            return _real_urlopen(target, *args, **kwargs)
        raise _NetworkBlocked(
            "テストから外に出ようとした。本番の宛先や API を"
            "叩かないこと。差し替えるか @pytest.mark.live を付ける: "
            + str(target)[:80])

    def guard(real: Any, label: str) -> Any:  # noqa: ANN401
        """本物を包む。**localhost は本物に通す。**

        通さずに None を返していたら、ローカルサーバを叩くテストが
        「応答が None」で落ちた(2026-10-20、2 件巻き込んだ)。
        遮断の狙いは本番に届かないことで、呼び出しを壊すことではない。
        """

        def wrapped(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            url = kwargs.get("url") or (args[0] if args else None)
            if url is not None and _is_local(url):
                return real(*args, **kwargs)
            raise _NetworkBlocked(
                f"テストが {label} で外に出ようとした: " + str(url)[:80])

        return wrapped

    try:
        import httpx
    except ImportError:
        pass
    else:
        for name in ("get", "post", "put", "patch", "delete", "request"):
            real = getattr(httpx, name, None)
            if real is not None:
                monkeypatch.setattr(httpx, name, guard(real, f"httpx.{name}"),
                                    raising=False)

    # requests も塞ぐ。openwakeword のモデル取得はここを通る(試験から 18 MB 取ってきた前例)
    try:
        import requests
    except ImportError:
        pass
    else:
        for name in ("get", "post", "put", "patch", "delete"):
            real = getattr(requests, name, None)
            if real is not None:
                monkeypatch.setattr(requests, name, guard(real, f"requests.{name}"),
                                    raising=False)

    monkeypatch.setattr(urllib.request, "urlopen", refuse, raising=False)

    try:
        import anthropic
    except ImportError:
        pass
    else:
        client = getattr(anthropic, "Anthropic", None)
        if client is not None:
            def no_api(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401
                raise _NetworkBlocked(
                    "テストが本番の API を使おうとした。"
                    "client を差し替えること")

            monkeypatch.setattr(client, "__init__", no_api, raising=False)
