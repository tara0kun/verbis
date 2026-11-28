# scripts/ — 起動語の学習と実験の道具

本体(`jarvis/`)には入れない、起動語の学習・較正と実験のための道具置き場。

## 起動語(wake word)

- `record_wake.py` / `stage_wake_clips.py` — 起動語の録音と切り分け。
- `make_wake_positives.py` / `make_wake_negatives.py` — 学習用の肯定例・否定例を作る。
- `flatten_noise.py` / `make_fp_validation.py` — 背景雑音と残響を学習が読む形に並べる /
  偽陽性の検証用の連続音声を作る。
- `train_wake.py` — 起動語の判定器を学習する。
- `check_wake_model.py` / `wake_curve.py` / `listen_wake.py` — 判定器の確認と閾値の曲線。

## その他

- `mutate.py` — 点検と実験の小物(変異で試験の効きを測る)。
