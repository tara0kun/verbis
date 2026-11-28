# このリポジトリについて（公開版スナップショット）

このリポジトリは、個人開発プロジェクト「Verbis（ヴェルビス）」（コード上の名前は `jarvis`）の**公開用スナップショット**です。
開発中のプライベートリポジトリから、公開して問題ないものだけを選別して収録しています。Git の履歴は含まれません。

## 収録しているもの

- 本体コード（`jarvis/`）
- 評価基盤（`eval/` のハーネス・プローブ・テスト一式）
- ベンチマーク（`bench/` の計測コード）
- 学習まわり（`train/` のデータ生成・学習スクリプト、`trainbox/` の課題サンドボックス）
- 補助スクリプト（`scripts/`）
- 設計ドキュメント（`docs/`、内部レビュー文書を除く）
- `README.md`

## 収録していないもの（選別で除外）

- 開発ログ（`PROGRESS.md`）— 他プロジェクトへの言及や運用メモを含むため
- 実行時データ（`data/`）— アシスタントの保留台帳やウェイクワード設定など、個人の運用データのため
- 学習データの実ファイル（`train/data/`）— 生成スクリプトは収録しているので、データ自体は再生成できます
- 計測の生結果（`eval/results/`、`bench/results/`）— 集計結果は `README.md` と `docs/results-history.md` に記載しています
- ゲーム画面のプローブ画像（`eval/game_probe/*.png`）— ゲーム画面のキャプチャのため
- 作業用サンドボックス（`sandbox/`）、内部レビュー文書（`docs/review-2026-10-29.md`）
- 内部の状況メモ（`STATUS.md`）— 内部の管理札や別プロジェクトへの言及を含むため
- 開発の進め方の指示文（`CLAUDE.md`）— 決まりの一部は `README.md` の「開発の進め方」に移した
- 生成された Modelfile 9 本（`train/Modelfile.jarvis-v5-q4`、`-v9`〜`-v16`）— 学習のたびに生成される成果物のため
- 初期の Modelfile 2 本（`train/Modelfile.jarvis-v0`、`-v0-adapter`）と、GGUF を自前で作る古い変換（`train/export_gguf.py`）— 後で誤りと分かった原因を書いた古い道のため。いまは `train/export_ollama.py` が Modelfile を書き出して登録まで行う
- 別の PC で動く自作エージェントを外から見張る層（`jarvis/` の agentwatch・eventlog・method・regression・advice・research・subscli・dots・means・patrol・replay・toast と対応する試験 13 本、`scripts/` の keepalive の 4 本・`ask_ops.py`・`check_delta.py`・`scripts/watch/` の 4 本。計 35 件）— 公開版の主題（音声アシスタント）から外れる別の運用の記録で、別の環境や別プロジェクトに結びついた記述を含むため。音声アシスタント本体とは import でつながっていない
- 本人の声で読み上げる実験の台本（`scripts/` の extract_speech・group_speakers・pick_speech・sift_usable・check_ref・ref_match・record_voice_hq・compare_same_text・say_as_me・voice_probe・voiced_calib・sitecustomize_torchaudio・train_when_free.sh。計 13 件）— 途中で止めた実験で、アシスタント本体と試験からは使っていない。録音の素材についての私的な記述を含むため

学習データの実物・評価課題（`sandbox/`）・作業ログ・生の計測結果は公開していません。
学習データは `train/generate_tool_data.py`・`train/gen_tools_v3.py`・`train/make_codetools.py`
などの生成スクリプトで作り直せますが、評価課題そのものは含まれないため、
数字の完全な再現はこのスナップショットだけではできません。

そのため、本文の中で除外ファイルに言及している箇所は、この公開版では参照先が存在しません。あらかじめご了承ください。
