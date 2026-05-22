#!/usr/bin/env bash
# =====================================================================
# reproduce.sh — 一键复现 SABR 模型从拟合到模拟到评估的完整流程
#
# 该脚本是 takeout 交付件的一部分,任何人都可以使用它在任意
# Linux/macOS 机器上复现 v7 和 v8 的拟合结果、模拟输出和评估报告。
#
# Prerequisites:
#   1. Python 3.11+ (pip install -r requirements.txt)
#   2. 训练数据: data/train_sp500_us10y.csv (1966-01-03 to 2025-10-02)
#
# Usage:
#   bash reproduce.sh                  # 使用默认设置
#   bash reproduce.sh --skip-fit       # 跳过拟合,直接使用已有 JSON
#   bash reproduce.sh --version v7     # 只运行 v7
# =====================================================================

set -euo pipefail

# --- 项目根目录自动检测 ---
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-python3}"
DATA="${PROJECT_ROOT}/data/train_sp500_us10y.csv"
if [[ ! -f "${DATA}" && -f "/home/u00134/data/train_sp500_us10y.csv" ]]; then
    DATA="/home/u00134/data/train_sp500_us10y.csv"
fi
SRC="${PROJECT_ROOT}"
OUT_DIR="${SRC}/data/generated"
FIG_DIR="${SRC}/outputs/figures"

# --- 默认参数 ---
SKIP_FIT=false
VERSION="all"
SEED=2026
YEARS=5

# --- 解析命令行参数 ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-fit)   SKIP_FIT=true;  shift ;;
        --version)    VERSION="$2";   shift 2 ;;
        --seed)       SEED="$2";      shift 2 ;;
        --years)      YEARS="$2";     shift 2 ;;
        --python)     PYTHON="$2";    shift 2 ;;
        -h|--help)
            echo "Usage: bash reproduce.sh [--skip-fit] [--version v7|v8|all] [--seed N] [--years N] [--python PATH]"
            exit 0
            ;;
        *)            echo "Unknown option: $1"; exit 1 ;;
    esac
done

mkdir -p "${OUT_DIR}" "${FIG_DIR}"

echo "============================================================"
echo " SABR Model — Full Reproduction Pipeline"
echo "============================================================"
echo " Python:    ${PYTHON}"
echo " Data:      ${DATA}"
echo " Seed:      ${SEED}"
echo " Years:     ${YEARS}"
echo " Skip fit:  ${SKIP_FIT}"
echo " Version:   ${VERSION}"
echo "============================================================"
echo ""

# ============================================================
# STEP 0: 环境检查
# ============================================================
echo "[0/5] Checking Python environment..."
${PYTHON} -c "
import sys
print(f'Python {sys.version}')
for pkg in ['numpy','pandas','scipy','matplotlib']:
    mod = __import__(pkg)
    print(f'  {pkg}=={mod.__version__}')
print('All core dependencies OK.')
"
echo ""

# ============================================================
# STEP 1: 拟合参数 (可跳过)
# ============================================================
if [[ "${SKIP_FIT}" == "false" ]]; then

    # --- v7: 20年单窗口拟合 ---
    if [[ "${VERSION}" == "all" || "${VERSION}" == "v7" ]]; then
        echo "[1a/5] Fitting v7 (20Y Single Window)..."
        ${PYTHON} "${SRC}/fitting/fit_sabr_from_train.py" \
            --input "${DATA}" \
            --output "${SRC}/SABR_fitted_5y_returns.csv" \
            --params-output "${SRC}/SABR_fitted_params_v7.json" \
            --lookback-years 20.0 \
            --fit-years 10.0 \
            --generate-years 5.0 \
            --drift-mode full-history \
            --maxiter 80 \
            --popsize 15 \
            --simulations 48 \
            --winsor-tail 0.005 \
            --seed ${SEED} \
            2>&1 | tee "${SRC}/fitting_log_v7.txt"
        echo ""
    fi

    # --- v8: 解耦校准 (Decoupled Calibration) ---
    if [[ "${VERSION}" == "all" || "${VERSION}" == "v8" ]]; then
        echo "[1b/5] Fitting v8 (Decoupled Calibration)..."
        ${PYTHON} "${SRC}/fitting/fit_sabr_from_train.py" \
            --input "${DATA}" \
            --output "${SRC}/SABR_fitted_5y_returns.csv" \
            --params-output "${SRC}/SABR_fitted_params_v8.json" \
            --lookback-long 60.0 \
            --lookback-medium 15.0 \
            --lookback-short 2.0 \
            --fit-years 10.0 \
            --generate-years 5.0 \
            --drift-mode full-history \
            --maxiter 80 \
            --popsize 15 \
            --simulations 48 \
            --winsor-tail 0.005 \
            --seed ${SEED} \
            2>&1 | tee "${SRC}/fitting_log_v8.txt"
        echo ""
    fi

else
    echo "[1/5] Skipping fitting (using existing JSON files)."
    echo ""
fi

# ============================================================
# STEP 2: 生成模拟路径
# ============================================================
run_simulation() {
    local VER="$1"
    local PARAMS_JSON="${SRC}/SABR_fitted_params_${VER}.json"
    local TAG="SABR_s${SEED}_${YEARS}y_${VER}"
    local RETURNS_CSV="${OUT_DIR}/${TAG}_returns.csv"

    if [[ ! -f "${PARAMS_JSON}" ]]; then
        echo "  Warning: ${PARAMS_JSON} not found, skipping ${VER}"
        return
    fi

    echo "[2/5] Generating ${VER} simulation (seed=${SEED}, ${YEARS} years)..."
    ${PYTHON} "${SRC}/fitting/SABR.py" \
        --params "${PARAMS_JSON}" \
        --output "${RETURNS_CSV}" \
        --years "${YEARS}" \
        --seed "${SEED}" \
        --no-plot

    echo "  Output: ${RETURNS_CSV}"

    # 收益率转价格水平
    ${PYTHON} "${SRC}/price_table_converter.py" \
        --input "${RETURNS_CSV}" \
        --output "${OUT_DIR}/${TAG}_returns_levels.csv" \
        diff-to-level

    echo "  Levels: ${OUT_DIR}/${TAG}_returns_levels.csv"
    echo ""
}

if [[ "${VERSION}" == "all" ]]; then
    run_simulation "v7"
    run_simulation "v8"
else
    run_simulation "${VERSION}"
fi

# ============================================================
# STEP 3: 运行统计评估
# ============================================================
echo "[3/5] Running multi-version statistical evaluation..."
if [[ -f "${SRC}/eval/sabr_parameter_sensitivity.py" ]]; then
    echo "  Running parameter sensitivity analysis (Monte Carlo bands)..."
    ${PYTHON} "${SRC}/eval/sabr_parameter_sensitivity.py" \
        --params "${SRC}"/SABR_fitted_params_v7.json "${SRC}"/SABR_fitted_params_v8.json \
        --hist-file "${DATA}" \
        --output "${FIG_DIR}/sabr_parameter_sensitivity.png" \
        --years "${YEARS}" \
        --num-seeds 20
fi

if [[ -f "${SRC}/compare_versions.py" ]]; then
    echo "  Generating multi-version comparison plot..."
    ${PYTHON} "${SRC}/compare_versions.py" \
        --years "${YEARS}" \
        --seed "${SEED}" \
        --hist-file "${DATA}" \
        --fig-output "${FIG_DIR}/SABR_version_comparison.png"
fi

echo ""

# ============================================================
# STEP 4: (Optional) 解耦校准分析
# ============================================================
if [[ -f "${SRC}/eval/decoupled_calibration/run_all.sh" ]]; then
    echo "[4/5] Running decoupled calibration analysis..."
    PYTHON="${PYTHON}" DATA="${DATA}" bash "${SRC}/eval/decoupled_calibration/run_all.sh"
    echo ""
else
    echo "[4/5] Decoupled calibration scripts not found, skipping."
    echo ""
fi

# ============================================================
# STEP 5: 输出汇总
# ============================================================
echo "============================================================"
echo " Done! All outputs:"
echo "============================================================"
echo ""
echo "  Parameter JSONs:"
ls -la "${SRC}"/SABR_fitted_params_v*.json 2>/dev/null || echo "    (none)"
echo ""
echo "  Simulated Data:"
ls -la "${OUT_DIR}"/*SABR*.csv 2>/dev/null || echo "    (none)"
echo ""
echo "  Evaluation Report:"
ls -la "${SRC}/eval/evaluation_report.md" 2>/dev/null || echo "    (none)"
echo ""
echo "  Figures:"
ls -la "${FIG_DIR}"/*.png 2>/dev/null || echo "    (none)"
ls -la "${SRC}/eval/evaluation_plots.png" 2>/dev/null || echo "    (none)"
echo ""
echo "============================================================"
