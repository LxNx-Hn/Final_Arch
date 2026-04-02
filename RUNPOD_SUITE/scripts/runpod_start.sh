#!/usr/bin/env bash
# runpod_start.sh — RunPod 시작 시 실행
# Usage:
#   bash scripts/runpod_start.sh taugrid-screen
#   bash scripts/runpod_start.sh taugrid-full
#   bash scripts/runpod_start.sh sngan-final36
#   bash scripts/runpod_start.sh            # 기본: taugrid-screen
set -euo pipefail

cd "$(dirname "$0")/.."
pip install -r requirements.txt

MODE="${1:-taugrid-screen}"

# 데이터 다운로드 (없으면 자동)
bash scripts/download_data.sh ./data

if [ "$MODE" = "taugrid-screen" ]; then
    echo "[MODE] Running tau-grid screening suite"
    python scripts/run_suite.py --config configs/suite_config_taugrid_v2legacy_v4_screen.json
elif [ "$MODE" = "taugrid-full" ]; then
    echo "[MODE] Running tau-grid full suite"
    python scripts/run_suite.py --config configs/suite_config_taugrid_v2legacy_v4_full.json
elif [ "$MODE" = "sngan-final36" ]; then
    echo "[MODE] Running final 36-run SNGAN V2/V4 tau-grid suite"
    python scripts/run_suite.py --config configs/suite_config_sngan_v2_v4_taugrid_final36.json
else
    echo "Unknown mode: $MODE (use 'taugrid-screen', 'taugrid-full', or 'sngan-final36')"
    exit 1
fi
