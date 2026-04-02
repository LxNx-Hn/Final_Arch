#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

BASE_CONFIG="${1:-configs/suite_config_final.json}"
NUM_SHARDS="${NUM_SHARDS:-4}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
PYTHON_BIN="${PYTHON_BIN:-python}"
LOG_ROOT="${LOG_ROOT:-./logs}"
SKIP_SPLIT="${SKIP_SPLIT:-0}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"

if [[ ! -f "$BASE_CONFIG" ]]; then
  echo "[error] base config not found: $BASE_CONFIG"
  exit 1
fi

IFS=',' read -r -a GPUS <<< "$GPU_IDS"

if [[ "${#GPUS[@]}" -lt "$NUM_SHARDS" ]]; then
  echo "[error] GPU_IDS count (${#GPUS[@]}) must be >= NUM_SHARDS (${NUM_SHARDS})"
  exit 1
fi

BASE_STEM="$($PYTHON_BIN - "$BASE_CONFIG" <<'PY'
import pathlib
import sys

print(pathlib.Path(sys.argv[1]).stem)
PY
)"

if [[ "$SKIP_SPLIT" != "1" ]]; then
  echo "[split] generating ${NUM_SHARDS} shards from ${BASE_CONFIG}"
  "$PYTHON_BIN" scripts/split_config.py \
    --config "$BASE_CONFIG" \
    --num-shards "$NUM_SHARDS" \
    --split-key models
fi

if [[ "$SKIP_DOWNLOAD" != "1" ]]; then
  echo "[prep] downloading required datasets once from ${BASE_CONFIG}"
  bash scripts/download_data.sh ./data --config "$BASE_CONFIG"
else
  echo "[prep] skip dataset pre-download due to SKIP_DOWNLOAD=1"
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_LOG_ROOT="${LOG_ROOT}/onepod_${BASE_STEM}_${STAMP}"
mkdir -p "$RUN_LOG_ROOT"

echo "[run] base_config=${BASE_CONFIG}"
echo "[run] num_shards=${NUM_SHARDS}"
echo "[run] gpu_ids=${GPU_IDS}"
echo "[run] logs=${RUN_LOG_ROOT}"

pids=()
names=()

for idx in $(seq 1 "$NUM_SHARDS"); do
  shard_cfg="configs/shards/${BASE_STEM}_shard$(printf '%02d' "$idx").json"
  if [[ ! -f "$shard_cfg" ]]; then
    echo "[error] shard config missing: $shard_cfg"
    exit 1
  fi

  gpu="${GPUS[$((idx - 1))]}"
  precheck="0"
  if [[ "$idx" -eq 1 ]]; then
    precheck="1"
  fi

  shard_name="shard$(printf '%02d' "$idx")"
  log_file="${RUN_LOG_ROOT}/${shard_name}.log"

  echo "[launch] ${shard_name} gpu=${gpu} precheck=${precheck} config=${shard_cfg}"
  CUDA_VISIBLE_DEVICES="$gpu" \
  PRECHECK_SNGAN_CIFAR="$precheck" \
  SKIP_DOWNLOAD=1 \
  MAX_PARALLEL=1 \
  bash scripts/run_final.sh "$shard_cfg" \
    > "$log_file" 2>&1 &

  pids+=("$!")
  names+=("$shard_name")
done

fail=0
for i in "${!pids[@]}"; do
  pid="${pids[$i]}"
  name="${names[$i]}"
  if wait "$pid"; then
    echo "[done] ${name} succeeded"
  else
    echo "[error] ${name} failed"
    fail=1
  fi
done

if [[ "$fail" -ne 0 ]]; then
  echo "[error] one or more shard runs failed. logs=${RUN_LOG_ROOT}"
  exit 1
fi

echo "[done] all shard runs completed successfully"
echo "[done] logs: ${RUN_LOG_ROOT}"
