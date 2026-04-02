#!/usr/bin/env bash
# runpod_start.sh — RunPod 시작 시 실행
# Usage:
#   bash scripts/runpod_start.sh final
#   bash scripts/runpod_start.sh            # 기본: final
set -euo pipefail

cd "$(dirname "$0")/.."
pip install -r requirements.txt

MODE="${1:-final}"

if [ "$MODE" = "final" ]; then
    CONFIG="configs/suite_config_final.json"
    echo "[MODE] Running final 84-run suite with precheck gate"
    bash scripts/download_data.sh ./data --config "$CONFIG"
    SKIP_DOWNLOAD=1 bash scripts/run_final.sh "$CONFIG"
else
    echo "Unknown mode: $MODE (use 'final')"
    exit 1
fi
