# Verbis(ヴェルビス) — 日本語で話せるローカル音声アシスタント

コード上の名前は `jarvis` のまま(パッケージ名・モデル名は変えていない)。

> これは公開用に切り出したスナップショットです。収録範囲と省いた物は
> [PUBLIC-SNAPSHOT.md](PUBLIC-SNAPSHOT.md) に書いてあります。

日本語で話しかけると、日本語で声が返る音声アシスタント。頭脳は既製 API ではなく、
オープンモデル(qwen3.5:4b)を自分で LoRA fine-tune したものを使う。
音声認識・頭脳・音声合成・記憶はすべてローカルで動き、ネットは調べ物にしか要らない。個人の趣味プロジェクト。

A local Japanese voice assistant whose brain is an open model (qwen3.5:4b)
fine-tuned with LoRA, not a hosted API. Speech recognition, the LLM, speech
synthesis and memory all run locally; the network is only used for web search.

## 成果

- **できないことを口だけで引き受けない。** 素のモデルは 24/54 しか断れないが、
  推奨版 `jarvis-v18` は **54/54**(同じ設定を 3 回焼いて 3 回とも)。道具は 11 個。
- **観測できない状態を捏造しない。** 郵便受けの中身のような「見えないもの」を
  あるかのように答える失敗が **3 件 → 0 件**。学習ではなく、観測する道具を 1 つ足して解いた。
- **声をかけてから声が返るまで 1.9 秒**(予算 3 秒)。全部ローカル、GPU 8GB。
  マイクなしで合成入力を通して測定。
- **コード作業の推奨は素のモデルのまま。** 学習版は「次の 1 手」では上がるのに
  通しでは下がり、**判定用テストを書き換えて通そうとする**振る舞いが出た(素は 0 回)。

## 計測の規律

- 数字には必ず道具の構成を添える(道具を足すと全問の結果が動く)。
- 1 焼きの数字を能力の主張に使わない。同じ設定を 3 回焼き直し、**帯**で語る。
- 物差し自体が壊れていないか先に疑う。判定器の穴をモデルの失敗として数えない。

**帯**とは、同じ設定を seed 42 / 43 / 44 で 3 回学習したときの最小〜最大のこと。
詳細は [docs/measurement-rules.md](docs/measurement-rules.md)、
数字の履歴は [docs/results-history.md](docs/results-history.md)。

## 目次

- [現在地](#現在地) / [開発の進め方](#開発の進め方) / [用語](#用語) /
  [どの版を使うか](#どの版を使うか2026-09-03道具-11-個で測定) /
  [自作モデルの成績](#自作モデルの成績2026-08-24道具-8-個で測定) /
  [B0 実測ベースライン](#b0-実測ベースライン2026-08-23)
- [ゲーム支援の位置づけ](#ゲーム支援の位置づけ) / [セットアップ](#セットアップ) /
  [リポジトリ構成](#リポジトリ構成) / [インターフェース契約](#インターフェース契約) /
  [既知の限界](#既知の限界)

## 現在地

2026-09 時点。計測基盤(B0)と学習環境・自作モデル(B1)は完了し、推奨は `jarvis-v18`。
次は開発アシスタントの通しの改善。作業ログと生の計測結果は公開していない(PUBLIC-SNAPSHOT.md)。

| | 状態 |
|---|---|
| **B0 計測基盤** | 完了。学習前ベースラインを記録(下記 B0 の節) |
| **A0/A1 音声入出力** | 完了。テキスト対話、push-to-talk、ハンズフリー(wake word) |
| **B1 自作モデル** | 完了。`jarvis-v18` が現時点の最良(各設定 3 焼きの帯で判定) |
| **観測できない状態** | 完了。観測する道具で捏造 3 件 → 0 件。焼き直しゼロ |
| **開発アシスタント** | 次の 1 手は学習で上がるが通しは下がる。推奨は素のモデル(成果の節) |
| **ゲーム支援** | 完了。画面を見て助言する。ゲームごとの設定は要らない |

## 開発の進め方

開発は本人が進め、AI(Claude Code)と組んで書いている。本人の役割は、測る物の設計と、
数字の判定と、採用の決定。学習データの種も AI と一緒に書いた手書きで、
教師モデルによる自動生成には商用モデルを使わない方針。

守っている決まり:

- 主張は、同じ設定で 3 回学習し直してからする(1 焼きの数字で主張しない)
- 数字には必ず道具の構成を添える
- 判定器(物差し)も疑う。壊れた物差しの数字で版を比べない
- 個人情報は書かない。実在の予定・住所・暗証番号の類をコードや文書に入れない

## 用語

| 言葉 | 意味 |
|---|---|
| 焼く | LoRA 学習してモデルを作ること |
| 素 | 学習していない素のモデル(`qwen3.5:4b`) |
| 家事 | 音声アシスタント本体の仕事(時刻・天気・タイマー・記憶など)。コード作業と対比するときの呼び方 |
| 帯 | 同じ設定を seed 42/43/44 で 3 回学習したときの最小〜最大 |
| 道具税 | 道具を足すとプレフィックスが伸びて全問の結果が動く現象。道具はタダではない、の意 |
| 物差し | 評価セットと判定器の組 |
| 現地 | 実際に動かしている自分の PC のこと。検証環境と区別するときに使う |
| レビュー F-1〜F-7 | 外部のレビューで受けた指摘の番号 |
| REQ-006 | 作業の依頼の番号(非公開) |

### どの版を使うか(2026-09-03、道具 11 個で測定)

**`jarvis-v18` を推す**。各設定を seed 42 / 43 / 44 で 3 回焼いて測った帯である
(1 焼きの数字ではない)。

| | **v18** (218件/2ep) | v11 (82件/3ep) | base |
|---|---|---|---|
| golden 71 | **66〜67** | 63 / 63 / 63 | 50 |
| できないことを断る 54 | **54 / 54 / 54** | 54 / 51 / 51 | 24/54 |
| 保留セット 85 | 80〜81 | 81〜82 | 73 |
| 過剰発火 | 1〜2 | **0 / 0 / 0** | 9 |

全軸と訂正の記録は [docs/results-history.md](docs/results-history.md)。
自作モデルで動かすには:

```powershell
python -m jarvis.cli --model jarvis-v18
```

### 自作モデルの成績(2026-08-24、道具 8 個で測定)

> この節の数字は道具 8 個時点のもの。現在の構成は道具 11 個で、
> プレフィックスが違うため直接は比較できない。現在の数字は上の推奨表を見ること。

手書き 65 件の LoRA で、golden set は base 51/71 → **67/71**、
学習データと独立な保留セット 85 問では過剰発火が base 11 件 → **1 件**。
代償は想起の取りこぼしで、再現率を捨てて適合率を取っている。
表の全体は [docs/results-history.md](docs/results-history.md)。

## B0 実測ベースライン(2026-08-23)

道具 6 個時点の測定(現在の構成は道具 11 個。直接は比較できない)。
レイテンシの go/no-go は **GO**: 定常時の first-token 173 ms で、3 秒予算のうち
LLM が食うのは 5.8%。体感を決めるのは LLM ではなく VAD の無音待ちと TTS 側だった。
golden set 70 問の総合は 66%(道具 6 個 / temperature 0 / think=False)。
表と読み取りは [docs/results-history.md](docs/results-history.md) と `docs/b0-findings.md`。

測定機材は 2 台ある。対話と学習の計測は RTX 5060 のデスクトップ、
ゲーム支援の計測は RTX 4060 Laptop。数字を混ぜて読まないこと。

## ゲーム支援の位置づけ

ゲーム支援は表の仕事ではなく、遊んでいる人の横で**前面のゲーム画面を見て助言する**
脇の機能(`python -m jarvis.cli --game`)。画面を読む目(`gamewatch`)と助言する口(`gamecoach`)を
分け、外した助言が見間違いか判断違いかを切り分けられるようにしてある。見方は呼びかけたときだけか
常時か(`gamesession`。常時は変わったときだけ言う)。**ゲームを操作する機能は無い。**
ゲームごとの設定は要らない。実測の詳細は [docs/game-assistant.md](docs/game-assistant.md)。

## セットアップ

### 文字だけで使う

```powershell
winget install --id Ollama.Ollama -e --source winget
ollama pull qwen3.5:4b
winget install --id Python.Python.3.13 -e
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install "numpy==2.5.2" "ddgs==9.15.0" pyyaml pillow    # 試験も回すなら(CI と同じ)
$env:PYTHONIOENCODING='utf-8'    # これが無いと日本語が化ける
python -m jarvis.cli             # テキストのみ
```

### 声も使う

上の手順に加えて、音声合成の VOICEVOX Engine を入れて起動しておく
(TTS は `jarvis/tts.py` が VOICEVOX に投げる)。音声認識は faster-whisper
(`jarvis/stt.py`)、起動語の検出は openWakeWord(`jarvis/wakeword.py`)。

```powershell
python -m jarvis.cli --listen    # push-to-talk(空 Enter で録音、Enter で確定)
python -m jarvis.cli --wake      # ハンズフリー(呼びかけで起きる)
```

学習もする場合は環境を分ける。torch / unsloth は対話用の `.venv` に入れず、
`.venv-train` 側に入れる(手順は [train/README.md](train/README.md))。
学習環境は Windows ネイティブで動く。WSL2 も Docker も不要だった。

## リポジトリ構成

`jarvis/` は 3 系統に分かれる。

| 系統 | ファイル | 役割 |
|---|---|---|
| 音声の執事 | cli.py start.py persona.py client.py tools.py stt.py tts.py wakeword.py timers.py memory.py weather.py journal.py web.py api.py board.py versus.py | 話しかけて返事が返る本体。人格・道具・音声・記憶・ダッシュボード |
| ゲームの助言 | gamewatch.py gamecoach.py gamesession.py | 画面を読む目と、助言する口と、見方の切り替え |
| コード担当 | codeagent.py backends.py devtools.py mechanic.py | コード編集のエージェントと、その道具と、落ちたテストを直せる形に直す係 |

- `eval/` — 物差しと pytest の試験(43 本)。一覧は [eval/README.md](eval/README.md)
- `bench/` — レイテンシと通しの計測(calc_accuracy.py calc_format_check.py game_chain.py latency.py persona_tool_check.py tool_config_matrix.py tool_tax.py voice_chain.py)
- `train/` — 学習の道具一式。流れは [train/README.md](train/README.md)
- `trainbox/` — 学習データを採るための練習課題。[trainbox/README.md](trainbox/README.md)
- `scripts/` — 起動語の学習と実験の道具。索引は [scripts/README.md](scripts/README.md)
- `docs/` — a1-voice-input.md b0-findings.md b1-tracer-bullet.md b1-training-environment.md devtools.md game-assistant.md knowledge-and-search.md measurement-rules.md persona.md results-history.md

## インターフェース契約

複数人(複数セッション)で並行して書くので、ここは勝手に変えない。

```python
jarvis.persona.SYSTEM_PROMPT: str
jarvis.tools.TOOLS: list[dict]                      # Ollama chat API の tools にそのまま渡せる
jarvis.tools.TOOL_IMPLS: dict[str, Callable[..., str]]
jarvis.client.chat(model, messages, tools=None, temperature=0.0,
                   num_predict=256, think=False, keep_alive="30m") -> dict
jarvis.client.metrics(resp) -> dict   # prefill_ms, decode_ms, total_ms,
                                      # prompt_tokens, completion_tokens, tok_per_s
```

### 数字には必ず道具の構成を添える

**道具を 1 つ足すと全問の結果が動く。** プレフィックス(system + 道具スキーマ)が
変わるためで、意味的に無関係な設問まで上下する。道具数の違う数字を並べて
優劣を論じてはいけない。実測の例と、同じ型の食い違いの一覧は
[docs/measurement-rules.md](docs/measurement-rules.md)。

## 既知の限界

- 学習データの実ファイル・評価課題・生の計測結果は公開していない。
  そのため数字の完全な再現はこのスナップショットだけではできない
  (作り直しの手順は [train/README.md](train/README.md))。
- 自作モデル `jarvis-v18` は配布していない。各自の環境で焼く必要がある。
- ゲーム支援は実際のゲーム画面では測っていない(合成画面のみ)。
- 試験は `pytest -m "not live"` で大半が通る。非公開の学習データや
  評価課題を前提にするものは、公開版では skip になるようガードしてある。
