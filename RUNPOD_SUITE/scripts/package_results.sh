#!/usr/bin/env bash
# package_results.sh
# Usage:
#   bash scripts/package_results.sh <outputs_dir> [archive_name] [--light]
# Examples:
#   bash scripts/package_results.sh outputs_taugrid_v2legacy_v4_full
#   bash scripts/package_results.sh outputs_taugrid_v2legacy_v4_full taugrid_full_20260402
#   bash scripts/package_results.sh outputs_taugrid_v2legacy_v4_full --light

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${1:-}"
if [ -z "$OUT_DIR" ]; then
    echo "Usage: bash scripts/package_results.sh <outputs_dir> [archive_name] [--light]"
    exit 1
fi

ARCHIVE_NAME=""
LIGHT=0
for arg in "${@:2}"; do
    if [ "$arg" = "--light" ]; then
        LIGHT=1
    elif [ -z "$ARCHIVE_NAME" ]; then
        ARCHIVE_NAME="$arg"
    fi
done

if [ ! -d "$ROOT_DIR/$OUT_DIR" ]; then
    echo "[error] outputs dir not found: $ROOT_DIR/$OUT_DIR"
    exit 1
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
if [ -z "$ARCHIVE_NAME" ]; then
    ARCHIVE_NAME="${OUT_DIR}_${STAMP}"
fi
ARCHIVE_PATH="$ROOT_DIR/${ARCHIVE_NAME}.zip"

cd "$ROOT_DIR"

if [ "$LIGHT" -eq 1 ]; then
    echo "[package] light mode: excluding fid_samples"
    zip -r "$ARCHIVE_PATH" \
        "$OUT_DIR" \
        "configs/suite_config_taugrid_v2legacy_v4_screen.json" \
        "configs/suite_config_taugrid_v2legacy_v4_full.json" \
        -x "$OUT_DIR/runs/*/fid_samples/*" \
        -x "*/__pycache__/*"
else
    zip -r "$ARCHIVE_PATH" \
        "$OUT_DIR" \
        "configs/suite_config_taugrid_v2legacy_v4_screen.json" \
        "configs/suite_config_taugrid_v2legacy_v4_full.json" \
        -x "*/__pycache__/*"
fi

echo "[package] done: $ARCHIVE_PATH"
