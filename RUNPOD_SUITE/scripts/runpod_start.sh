#!/usr/bin/env bash
# runpod_start.sh — RunPod 시작 시 실행
# Usage:
#   bash scripts/runpod_start.sh baseline   # baseline만 (1회)
#   bash scripts/runpod_start.sh vfls       # VFLS만 (반복 실험용)
#   bash scripts/runpod_start.sh            # 기본: VFLS만
set -euo pipefail

cd "$(dirname "$0")/.."
pip install -r requirements.txt

MODE="${1:-vfls}"

# 데이터 다운로드 (없으면 자동)
bash scripts/download_data.sh ./data

if [ "$MODE" = "baseline" ]; then
    echo "[MODE] Running BASELINE only (1-time)"
    python scripts/run_suite.py --config configs/suite_config_baseline.json
elif [ "$MODE" = "vfls" ]; then
    echo "[MODE] Running VFLS models only"
    python scripts/run_suite.py --config configs/suite_config.json
else
    echo "Unknown mode: $MODE (use 'baseline' or 'vfls')"
    exit 1
fi
