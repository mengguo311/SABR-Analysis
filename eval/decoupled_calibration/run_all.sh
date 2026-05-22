#!/usr/bin/env bash
# run_all.sh — Run all 3 decoupled calibration analysis scripts and generate summary.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/outputs"
DATA="${DATA:-/home/u00134/data/train_sp500_us10y.csv}"

echo "============================================================"
echo " Decoupled Calibration Analysis Pipeline"
echo " $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================================"
echo ""

PYTHON="${PYTHON:-python3}"

# Activate conda only if we are using the default command and the env exists
if [[ "${PYTHON}" == "python3" || "${PYTHON}" == "python" ]]; then
    if conda env list 2>/dev/null | grep -q 'mizuho'; then
        eval "$(conda shell.bash hook)"
        conda activate mizuho || true
    fi
fi

mkdir -p "${OUT_DIR}"

# --- Script 01: Structural Breaks ---
echo ""
"${PYTHON}" "${SCRIPT_DIR}/01_structural_breaks.py" --data "${DATA}" --output-dir "${OUT_DIR}"

# --- Script 02: Correlation Regimes ---
echo ""
"${PYTHON}" "${SCRIPT_DIR}/02_correlation_regimes.py" --data "${DATA}" --output-dir "${OUT_DIR}" --n-regimes 2

# --- Script 03: Volatility Memory ---
echo ""
"${PYTHON}" "${SCRIPT_DIR}/03_volatility_memory.py" --data "${DATA}" --output-dir "${OUT_DIR}"

# --- Generate Summary Report ---
echo ""
echo "============================================================"
echo " Generating Calibration Summary Report"
echo "============================================================"

"${PYTHON}" -c "
import json
from pathlib import Path

out = Path('${OUT_DIR}')
reports = {}
for fname in ['structural_breaks.json', 'correlation_regimes.json', 'volatility_memory.json']:
    p = out / fname
    if p.exists():
        with open(p) as f:
            reports[fname.replace('.json', '')] = json.load(f)

lines = ['# Decoupled Calibration Summary Report', '']
lines.append('| Parameter Group | Recommended Window | Method | Conclusion |')
lines.append('| :--- | :---: | :--- | :--- |')

for name, r in reports.items():
    group = r.get('parameter_group', name)
    window = r.get('recommended_window_years', '?')
    method = r.get('method', '?')
    conclusion = r.get('conclusion', '?')
    lines.append(f'| {group} | **{window}Y** | {method} | {conclusion} |')

lines.append('')
lines.append('---')
lines.append('')
lines.append('## Detailed Recommendations')
lines.append('')

for name, r in reports.items():
    lines.append(f'### {r.get(\"parameter_group\", name)}')
    lines.append(f'- Window: **{r.get(\"recommended_window_start\", \"?\")}** to present ({r.get(\"recommended_window_years\", \"?\")} years)')
    lines.append(f'- {r.get(\"conclusion\", \"\")}')
    lines.append('')

summary_path = out / 'calibration_summary.md'
summary_path.write_text('\n'.join(lines))
print(f'Summary report: {summary_path}')
"

echo ""
echo "============================================================"
echo " All analyses complete. Outputs in: ${OUT_DIR}"
echo "============================================================"
ls -la "${OUT_DIR}"
