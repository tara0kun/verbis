# B1 学習環境の前提(調査結果)

調査日 2026-08-23。RTX 5060 / VRAM 8GB / Blackwell (sm_120) という実機確定を受けた、
LoRA 学習に入る前の前提整理。B1 に着手する時点で情報が古くなっていないか確認すること。

---

## 結論

| 項目 | 結論 |
|---|---|
| B0 で PyTorch は必要か | **不要**。評価基盤は Ollama HTTP API と標準ライブラリで足りる |
| Ollama on RTX 5060 | 公式サポート対象(compute capability 12.0 に RTX 5060 が明記) |
| **VRAM 8GB で 4B を学習できるか** | **QLoRA 4bit なら可能(3.8〜4.2GB)。bf16 LoRA は不可(10〜11GB)** |
| PyTorch の CUDA ビルド | Windows + Python 3.13 は **cu130 か cu132**。cu128 は torch 2.9.1 で更新停止 |
| bitsandbytes | sm120 対応済み(公式ビルドマトリクスに明記)。`pip install bitsandbytes` で足りる |
| 学習の主軸 | **ローカル RTX 5060(WSL2 か Docker)を主、Kaggle T4×2 を退避先** |

構想書 v3 では「GPU 未確定のため無料クラウド(分岐 A)で開始」としていたが、
**8GB の Blackwell が実在したことで、QLoRA ならローカルで回せる**ことが確定した。
T4 の bf16 非対応という懸念も、ローカルで回す限り無関係になる。

## Qwen3.5-4B 固有の落とし穴(重要)

### 1. 語彙が 248,320 と巨大

logits の materialize が致命的になる。seq 2048 × 248,320 × 2 bytes (bf16) ≒ **1.0 GB**、
交差エントロピー計算の fp32 昇格を含めると 2〜3 GB が一瞬で消える。

Unsloth は Apple の Cut Cross Entropy を統合しており、logits を global memory に
materialize せず on-the-fly で log-sum-exp を取る(公称 VRAM 60%減)。
**これがあるから 8GB で成立する。無効化しないこと。**

### 2. マルチモーダル(vision encoder 同梱)

`architectures: ["Qwen3_5ForConditionalGeneration"]`、vision_config は depth 24 / hidden 1024。
音声アシスタント用途では vision は完全に不要。

**LoRA のターゲットを text 側の attention / MLP に限定し、vision tower は凍結する。**
学習パラメータもオプティマイザ状態も減り、8GB に収める助けになる。

### 3. thinking が既定で ON

HF のモデルカード上、Qwen3.5 は thinking モードが既定で有効。
Ollama では `think: false` を明示しないと思考が出る。
B0 の実測では think=True は応答完了を +572 ms 遅らせた(`docs/b0-findings.md` 第4節)。
**学習データにも評価にも thinking を混入させないこと。**

## Windows での構成方針

決定的な差は **Triton**:

| パッケージ | Windows wheel |
|---|---|
| `triton`(公式) | **なし**(Linux のみ) |
| `triton-windows`(コミュニティ) | あり |

Unsloth は Triton カーネルが心臓部なので、ネイティブ Windows では第三者パッケージに依存する。
Unsloth 公式ドキュメント自身が Windows ユーザーには Docker を第一に推している。

**方針: 推論(Ollama)はネイティブ Windows、学習は WSL2 か Docker、と分ける。**
両者は Ollama の HTTP API 越しにしか接触しないので、この分離で摩擦が最小になる。

## Unsloth のバージョン運用

changelog に「2026-05-31 For now Blackwell will have delayed releases」との記載があり、
**Blackwell 向けビルドはリリースが遅れることがある**。
最新に追従せず、動いたバージョンを固定して運用すること。

Qwen3.5 自体は対応済み(`unsloth/Qwen3.5-4B` 等が HF に存在)。

## Ollama の環境変数(A フェーズの運用にも効く)

| 変数 | 既定 | 推奨 | 理由 |
|---|---|---|---|
| `OLLAMA_CONTEXT_LENGTH` | **4096** | 8192〜16384 | **既定が 4096 なのは要注意**。評価の再現性のため明示的に固定すべき |
| `OLLAMA_KEEP_ALIVE` | 5m | **-1**(永久常駐) | B0 実測でコールドロードは 52 秒。音声用途では常駐が必須 |
| `OLLAMA_KV_CACHE_TYPE` | `f16` | B0 では `f16` のまま | `q8_0` / `q4_0` も選べるが**全モデルに効くグローバル設定**。ベースライン計測中は動かさない |
| `OLLAMA_NUM_PARALLEL` | 1 | 1 | 並列数ぶんコンテキストが乗算され VRAM を食う。単一ユーザーなら 1 |
| `OLLAMA_MODELS` | `C:\Users\<user>\.ollama\models` | 必要なら D: | 変更後はタスクトレイの Ollama を Quit して再起動しないと効かない |

推論時の VRAM 見積り: Qwen3.5-4B Q4_K_M は重み 3.4 GB + KV 32 KiB/token。
`num_ctx 16384` でも合計 4.3 GB 程度で、8GB に余裕で収まる。

---

## 【実測 2026-08-23】環境構築は完了。Windows ネイティブで学習が回った

調査時点の想定を実機で確認した。**WSL2 も Docker も不要だった。**

### 構成(確定)

| 項目 | 値 |
|---|---|
| venv | `.venv-train`(対話用の `.venv` とは分離) |
| torch | **2.11.0+cu130** |
| unsloth | 2026.8.19 |
| bitsandbytes | 0.50.1 |
| triton-windows | 3.7.1.post27 |
| transformers / peft / trl | 5.5.0 / 0.20.0 / 0.24.0 |
| モデル | `unsloth/Qwen3.5-4B` 4bit |

Unsloth の起動時表示: `Bfloat16 = TRUE. FA [Xformers = None. FA2 = False]`。
Windows なので Flash Attention は載らないが、この規模では問題にならなかった。

### VRAM の実測(RTX 5060 / 8,151 MiB)

| 段階 | VRAM | 増分 |
|---|---|---|
| 4bit 読み込み後 | 4,271 MiB | +3,205 |
| LoRA 付与後(r=16) | 4,353 MiB | +82 |
| **学習中(seq 1024 / batch 1 / grad_accum 8)** | **4,676 MiB** | +296 |
| **空き** | **3,475 MiB** | |

**調査の予測どおり QLoRA 4bit なら余裕で載る。** bf16 LoRA(10〜11GB 想定)は不可のまま。
空きが 3.4GB あるので、系列長を 2048 に伸ばすか batch を上げる余地がある。

学習対象は 21,233,664 パラメータ(全体の 0.47〜0.81%。数え方で変わる)。
vision tower は `target_modules` に含めないことで凍結できている。

### 学習の実測

ダミー会話 8 件・3 step で loss が 2.677 → 2.145 → 1.749 と低下。ループは正常に回る。

- **1 step 目だけ 92 秒**(カーネルのコンパイル)。2 step 目以降は 2〜3 秒
- Ollama と Whisper は事前にアンロードする必要がある
  (`train/check_env.py` が自動で降ろす)。**学習と対話は同居できない**

### 踏んだ落とし穴

**1. Unsloth のインストールが torch を CPU 版に置き換える**

`pip install unsloth` を実行すると、PyPI の `torch`(CPU 版)が
cu130 ビルドを上書きし、`torch.cuda.is_available()` が False になった。

```
# unsloth を入れた後に、必ず torch を入れ直す
pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu130 --force-reinstall --no-deps
```

`--no-deps` を付けるのは、依存解決が再び走って同じことを繰り返すのを防ぐため。
**環境を作り直すときは必ずこの順序で。**

**2. tokenizer ではなく Qwen3VLProcessor が返る**

Qwen3.5-4B はマルチモーダルなので `from_pretrained` の 2 番目の戻り値は
`Qwen3VLProcessor` で、`len()` を持たない。中の tokenizer は
`processor.tokenizer` で取れる(語彙数 248,077)。

**3. chat template が空の thinking ブロックを挿入する**

```
<|im_start|>assistant
<think>
</think>
おはようございます。…<|im_end|>
```

推論時も `think=False` で同じ形になるので現状は整合しているが、
**学習データを作るときはこの形を保つこと**。ここがずれるのが最頻出の事故。

**4. eos_token_id が自動で書き換わる**

`Updated tokens: {'eos_token_id': 248046}` という警告が出た。
tokenizer とモデル config の不一致を transformers が自動で揃えている。
GGUF に変換して Ollama に持ち込むとき、ここが噛み合わないと出力が止まらなくなる。
**B1 の変換時に必ず確認すること。**

---

## 【実測】GGUF 変換は失敗した。Ollama への safetensors 直接インポートに切り替え

`save_pretrained_gguf()` は 16bit マージまでは成功したが、
**GGUF への変換で止まった**。

```
Unsloth: Merging weights into 16bit: 100%|██████████| 2/2 [02:04<00:00, 62.42s/it]
[WARNING] Could not resolve a llama.cpp release (401 Client Error: Unauthorized
          for url: https://api.github.com/repos/unslothai/llama.cpp/releases/latest)
[WARNING] Could not resolve a llama.cpp release (401 ... ggml-org/llama.cpp ...)
[WARNING] No prebuilt llama.cpp bundle matches this host - falling back to source build.
```

原因は 2 つ重なっている。

1. **GitHub API が 401 を返す**(未認証リクエストのレート制限)。
   ビルド済みバイナリを取得できない
2. **この環境にビルドツールが無い**(cmake / gcc / MSVC いずれも不在)。
   ソースビルドへのフォールバックも成立しない

### 代替経路: Ollama は safetensors を直接読める

16bit マージ済みのディレクトリ(8.9GB)はできているので、
これを Ollama に直接インポートすれば GGUF を経由しなくてよい。

```
ollama create jarvis-v0 -f Modelfile.jarvis-v0
```

(当時の `train/Modelfile.jarvis-v0` は公開版では省いた。いまは `train/export_ollama.py` が
Modelfile を書き出して `ollama create` まで行う)

```dockerfile
FROM ./outputs/jarvis-v0-gguf
TEMPLATE {{ .Prompt }}
RENDERER qwen3.5
PARSER qwen3.5
```

### 【重要な訂正】Modelfile の TEMPLATE は「流用」しなくてよかった

調査段階では「base の TEMPLATE を丸ごとコピーしないと tools 分岐が失われる」
としていたが、**Ollama 0.32 系では事情が違った**。

`ollama show --modelfile qwen3.5:4b` の実物:

```dockerfile
TEMPLATE {{ .Prompt }}
RENDERER qwen3.5
PARSER qwen3.5
```

複雑な Go テンプレートではなく、**モデル種別ごとの組み込みレンダラ**を指定している。
tools と thinking の分岐はレンダラ側が持つ。したがって:

- **やるべきこと**: `RENDERER` と `PARSER` を base と同じ値にする
- **やってはいけないこと**: TEMPLATE に自作の Go テンプレートを書く。
  組み込みレンダラが外れて function calling が黙って死ぬ

### SYSTEM を Modelfile に焼かない理由

人格の骨格は `jarvis/persona.py` の `SYSTEM_PROMPT` が持ち、呼び出し側が毎回渡す。
Modelfile に `SYSTEM` を書くと、評価ハーネスが渡す SYSTEM と二重になったり、
学習時と違う SYSTEM で推論する事故が起きる。**人格の定義は 1 箇所に置く。**

## B1 着手時の最初の 1 日でやること

1. WSL2 か Docker のどちらで学習環境を作るか決めて構築する
2. PyTorch cu130 系 + Unsloth + bitsandbytes を入れ、**バージョンを固定して記録する**
3. `unsloth/Qwen3.5-4B` を QLoRA 4bit でロードできるところまで確認(学習はまだしない)
4. vision tower を凍結し text 側だけを LoRA ターゲットにする設定を確認
5. **VRAM 実測**: ロード直後と 1 step 後の使用量。8GB に収まる seq 長とバッチの上限を割り出す

---

## 【訂正 2026-08-24】「Ollama への取り込みは行き止まり」は誤りだった

**この節は当初「行き止まり」と結論していた。検証エージェントの独立検証で
REFUTED になったので全面的に書き直す。** 誤った推論を残しておくと将来の自分が
同じ穴に落ちるため、何をどう間違えたかも併記する。

実機で `ollama create` した fine-tune 済みモデルが、実際に応答した。

```
PROMPT='おはよう。'   elapsed=9.7s  done_reason=stop
  おはようございます。お元気でお過ごしでしょうか。
base qwen3.5:4b の同一プロンプト(temperature 0)
  おはようございます!🌞 今日も元気いっぱいに活動しましょうか?…
```

出力が base と別物なので、LoRA が効いた状態で載っていることも確認できている。

### 真の原因: `preprocessor_config.json` が無かった

`llama-server.exe` に blob を直接読ませると、エラーが理由を名指しする。

```
clip_init: failed to load model '...sha256-c99afcd627643d6...':
  load_hparams: image_mean/image_std arrays must have at least 3 elements, got 0 and 0
mtmd_init_from_file: error: Failed to load CLIP model from ...
```

`clip.vision.image_mean` / `image_std` は `preprocessor_config.json` からしか来ない。
Unsloth の 16bit マージ出力にはこのファイルが含まれていなかった。
そのため image_mean 無しの mmproj GGUF が作られ、llama.cpp の clip loader が落ちていた。
`processor_config.json` は別物で、Ollama の変換器は読まない。

### 直し方(再現手順)

1. base のスナップショットから **1 ファイルだけ** コピーする

   ```
   ~/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B/snapshots/<hash>/preprocessor_config.json
     → train/outputs/<merged-dir>/preprocessor_config.json
   ```

2. `config.json` は `Qwen3_5ForConditionalGeneration` **のまま**にする
   (テキスト専用への書き換えは逆効果。下記参照)
3. 既存の Modelfile (`FROM <dir>` + `TEMPLATE {{ .Prompt }}` + `RENDERER qwen3.5`
   + `PARSER qwen3.5`) でそのまま `ollama create`

変換は F16 で約 35〜40 分、blob は 9.3GB(model 8.67GB + projector 675MB)。

### 当初の主張と、検証後の判定

| 当初の主張 | 判定 | 実際 |
|---|---|---|
| `ollama create` は通るが推論時に CLIP で落ちる | CONFIRMED | 完全に再現した |
| **base は vision の重みを1つも持っていない** | **REFUTED** | `model.visual.*` が **297 個**ある。生成された mmproj も 298 tensor / 675MB の実重み。「中身が無いから落ちる」は事実と違う |
| `Qwen3_5ForCausalLM` に書き換えると `unsupported architecture` | CONFIRMED | ただし**方向が逆**。Ollama の変換器が受けるのは `ForConditionalGeneration` の方(v0.32.15 `convert/convert.go:353`)。書き換えたのが敗因だった |
| `ADAPTER` はパス指定を変えても全滅 | CONFIRMED(理由が違う) | パスではない。blob を直接 upload して API を手で叩いても `unsupported architecture`。`ConvertAdapter` は `llama` と `gemma2` の 2 arch だけ対応で Qwen 系は非対応 |
| **GGUF 変換は 401 とビルドツール不在で不可能** | **REFUTED** | llama.cpp は最初から不要。`ollama create` が内部で GGUF を作る。`llama-quantize.exe` も Ollama に同梱されている |
| 公式 `qwen3.5:4b` は vision 無しの別ソース | REFUTED | 公式にも `v.*` 393 tensor と `qwen35.vision.image_mean=[0.5,0.5,0.5]` がある。違いは image_mean が入っているかどうかだけ |

`ADAPTER` 経路だけは本当に行き止まりだが、理由は
「PEFT の `adapter_model.safetensors` が `model*.safetensors` の glob に合わない」
ではなく(リネームすれば glob は通る)、**Qwen 系の arch がそもそも非対応**だという点。

### 何を間違えたか

`Failed to load CLIP model` を見て「vision の重みが無いのだろう」と推測し、
**重みの本数を数えずに** 結論を書いた。数えれば 297 個あるとすぐ分かった。
`llama-server` を直接叩けば `image_mean/image_std` とエラーが名指ししていた。
1 コマンドで確かめられる主張を推測で断定した結果、
「行き止まり」という誤った結論が数時間残った。

### まだ確かめていないこと

- **量子化版**: F16(9.3GB)でしか確認していない。`-q q4_K_M` は未実行
- **品質**: 生成は 3 プロンプトのみ。golden set 70 問と tool calling の
  round-trip は未実行。人格と道具呼び出しが保たれているかは**未測定**
- **MTP の扱い**: 生成 GGUF は `block_count = 33` で MTP 層が `blk.32` に
  畳み込まれている(公式は 32 + `mtp.*` 15 tensor 分離)。
  出力は破綻していないが、精度への影響は未確認

### 当面の方針: transformers 側で測る

評価という本来の目的を優先し、`train/eval_hf.py` を用意した。

- golden set をそのまま流し、`eval/harness.py` と同じ列の CSV を出す
- 判定は `eval/test_style.py` の `check_style` / `check_expectations` を再利用する
  (人格の判定ロジックを二重に持たない)
- ツール呼び出しは chat template が描画する形式を正規表現で解析し、
  `jarvis.tools.call_tool` で実行して round-trip まで回す
- **base も同じ経路で測る。** 量子化もサンプリング実装も揃えないと
  LoRA の効果を分離できない

`eval/compare.py` でそのまま比較できる。

### Ollama に載せるときの手順(検証済み)

上の「直し方」を実行すれば載る。学習し直しも llama.cpp のビルドも要らない。
`ADAPTER` だけは Qwen 系が非対応なので、マージ済みの重みを `FROM` で渡すこと。
