# train/ — 学習まわり

自作モデル(jarvis-v18 など)を焼くための道具一式。流れはこの順。

1. **環境確認** — `check_env.py`(VRAM 実測と疎通確認。学習前に Ollama の
   モデルをアンロードする)。続けて `smoke_train.py` で小さく回して配線を見る。
2. **データ作り** — 3 種類ある。
   - `generate_data.py` / `generate_tool_data.py`: 家事の道具まわりの種データを作る
   - `make_codetools.py`: コード作業の道具データを作る(評価セットとの
     類似度ゲート付き)
   - `harvest.py` / `make_harvested.py`: 解けた軌跡を採取して学習データに変換する
     (採取は評価セットに触れない。守る対象の控えを取ってから動く)
3. **学習** — `train_lora.py`(QLoRA)。版を主張するときは同じ設定を
   seed 42 / 43 / 44 で 3 回焼き、帯で語る(README の「計測の規律」)。
4. **評価と登録** — `eval_hf.py`(transformers 経由で base と LoRA を同一条件で比べる)、
   `export_ollama.py`(16bit マージ → `ollama create` で登録)。

## 使わなくなった物

- GGUF を自前で作る古い変換と、ADAPTER 方式の Modelfile は公開版では省いた
  (PUBLIC-SNAPSHOT.md)。現行は `export_ollama.py`
  (`ollama create` が内部で GGUF を作るので llama.cpp のビルドは要らない)。

## 公開していない物

- `train/data/` の実ファイル(学習データそのもの)。作り直しは上の生成
  スクリプト 3 種と採取で行う。手順の前提として実ファイルのパスが
  要る箇所は、公開版ではそのままでは動かない。
- `train/outputs/`(焼いたアダプタの出力)。
