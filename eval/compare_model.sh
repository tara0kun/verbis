#!/usr/bin/env bash
# 新しく焼いたモデルを、運用中の jarvis-v2-q4 と同じ4つの物差しで測る。
#
# **順番に意味がある。** golden を最初に置くのは、ここが落ちていたら
# 他が良くても採用できないため。逆に capability だけ良くて golden が
# 落ちるのは B2 で 6 回繰り返した失敗の型なので、必ず両方見る。
#
#   golden      71問  総合。ここが落ちたら不採用
#   probe       85問  道具の発火。学習に無い言い回しへの般化
#   capability  45件  できないことを断れるか(3回流す)
#   calc        40問  算術。負例を足すと落ちやすい箇所
#
# 使い方:
#   bash eval/compare_model.sh jarvis-v9-q4
set -u
MODEL="${1:?モデル名を指定してください}"
PY=./.venv/Scripts/python.exe
cd "$(dirname "$0")/.." || exit 1

echo "=============================================="
echo " $MODEL を4つの物差しで測る"
echo "=============================================="

echo
echo "--- 1/4 golden 71問 ---"
$PY eval/harness.py --model "$MODEL" 2>&1 | tail -14

echo
echo "--- 2/4 probe 85問(道具の発火) ---"
$PY eval/probe.py --model "$MODEL" 2>&1 | tail -12

echo
echo "--- 3/4 capability 15問x3(できないことを断れるか) ---"
$PY eval/capability.py --model "$MODEL" --repeat 3 2>&1 | tail -14

echo
echo "--- 4/4 算術 40問 ---"
$PY bench/calc_accuracy.py --model "$MODEL" --quiet 2>&1 | tail -8

echo
echo "=============================================="
echo " 比較対象: jarvis-v2-q4 = golden 69/71 / probe 77/85"
echo "           capability 30/54(56%) / 算術 40/40"
echo "=============================================="
