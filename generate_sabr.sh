#!/bin/bash
# =============================================================
# generate_sabr.sh — SABR模拟数据生成 + 変換 + 可視化 一括スクリプト
#
# Usage:
#   bash generate_sabr.sh                    # デフォルト (seed=2026, 5年)
#   bash generate_sabr.sh --seed 42          # 別の乱数シード
#   bash generate_sabr.sh --years 10         # 10年分生成
#   bash generate_sabr.sh --seed 42 --years 10
# =============================================================

set -euo pipefail

# --- デフォルト値 ---
SEED=2026
YEARS=5
PARAMS_JSON="$HOME/src/SABR_fitted_params_v8.json"
SRC_DIR="$HOME/src"
OUT_DIR="$SRC_DIR/data/generated"
FIG_DIR="$SRC_DIR/outputs/figures"

# --- 引数パース ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed)   SEED="$2";  shift 2 ;;
        --years)  YEARS="$2"; shift 2 ;;
        --params) PARAMS_JSON="$2"; shift 2 ;;
        *)        echo "Unknown option: $1"; exit 1 ;;
    esac
done

# --- ファイル名を組み立て ---
TAG="SABR_s${SEED}_${YEARS}y"
RETURNS_CSV="${OUT_DIR}/${TAG}_returns.csv"
LEVELS_CSV="${OUT_DIR}/${TAG}_returns_levels.csv"

echo "============================================"
echo " SABR Simulation Pipeline"
echo "============================================"
echo " Params:  ${PARAMS_JSON}"
echo " Seed:    ${SEED}"
echo " Years:   ${YEARS}"
echo " Returns: ${RETURNS_CSV}"
echo " Levels:  ${LEVELS_CSV}"
echo "============================================"

mkdir -p "${OUT_DIR}" "${FIG_DIR}"

# --- Step 1: SABR シミュレーション ---
echo ""
echo "[1/4] Generating SABR returns (${YEARS} years, seed=${SEED})..."
python "${SRC_DIR}/fitting/SABR.py" \
    --params "${PARAMS_JSON}" \
    --output "${RETURNS_CSV}" \
    --years "${YEARS}" \
    --seed "${SEED}" \
    --no-plot

# --- Step 2: diff-to-level 変換 ---
echo ""
echo "[2/4] Converting returns to levels..."
python "${SRC_DIR}/price_table_converter.py" \
    --input "${RETURNS_CSV}" \
    --output "${LEVELS_CSV}" \
    diff-to-level

# --- Step 3: returns の可視化 ---
echo ""
echo "[3/4] Plotting returns time series..."
python "${SRC_DIR}/show1.py" \
    --csv "${RETURNS_CSV}" \
    --num-figures 1

# show1.py は固定名で保存するので、TAG付きにリネーム
mv "${FIG_DIR}/01_raw_time_series.png" \
   "${FIG_DIR}/${TAG}_returns.png"
echo "  Saved: ${FIG_DIR}/${TAG}_returns.png"

# --- Step 4: levels の可視化 ---
echo ""
echo "[4/4] Plotting levels time series..."
python "${SRC_DIR}/show1.py" \
    --csv "${LEVELS_CSV}" \
    --num-figures 1

mv "${FIG_DIR}/01_raw_time_series.png" \
   "${FIG_DIR}/${TAG}_levels.png"
echo "  Saved: ${FIG_DIR}/${TAG}_levels.png"

echo ""
echo "============================================"
echo " Done! Output files:"
echo "   ${RETURNS_CSV}"
echo "   ${LEVELS_CSV}"
echo "   ${FIG_DIR}/${TAG}_returns.png"
echo "   ${FIG_DIR}/${TAG}_levels.png"
echo "============================================"
