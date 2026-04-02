#!/usr/bin/env bash
# runpod_start.sh — RunPod 시작 시 실행
# Usage:
#   bash scripts/runpod_start.sh final
#   bash scripts/runpod_start.sh            # 기본: final
set -euo pipefail

cd "$(dirname "$0")/.."
pip install -r requirements.txt

MODE="${1:-final}"

# 데이터 다운로드 (없으면 자동)
bash scripts/download_data.sh ./data

if [ "$MODE" = "final" ]; then
    echo "[MODE] Running final 84-run suite with precheck gate"
    bash scripts/run_final.sh configs/suite_config_final.json
else
    echo "Unknown mode: $MODE (use 'final')"
    exit 1
fi
