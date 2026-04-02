#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

BASE_CONFIG="${1:-configs/suite_config_final.json}"
NUM_SHARDS="${NUM_SHARDS:-4}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
SHARD_MAX_PARALLEL="${SHARD_MAX_PARALLEL:-2}"
PYTHON_BIN="${PYTHON_BIN:-}"
LOG_ROOT="${LOG_ROOT:-./logs}"
SKIP_SPLIT="${SKIP_SPLIT:-0}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"

if [[ -z "$PYTHON_BIN" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  else
    echo "[error] python interpreter not found (python3/python)"
    exit 1
  fi
fi

if [[ ! -f "$BASE_CONFIG" ]]; then
  echo "[error] base config not found: $BASE_CONFIG"
  exit 1
fi

IFS=',' read -r -a GPUS <<< "$GPU_IDS"

if ! [[ "$SHARD_MAX_PARALLEL" =~ ^[0-9]+$ ]] || [[ "$SHARD_MAX_PARALLEL" -lt 1 ]]; then
  echo "[error] SHARD_MAX_PARALLEL must be a positive integer (got: ${SHARD_MAX_PARALLEL})"
  exit 1
fi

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
  bash scripts/download_data.sh --config "$BASE_CONFIG"
else
  echo "[prep] skip dataset pre-download due to SKIP_DOWNLOAD=1"
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_LOG_ROOT="${LOG_ROOT}/onepod_${BASE_STEM}_${STAMP}"
mkdir -p "$RUN_LOG_ROOT"

echo "[run] base_config=${BASE_CONFIG}"
echo "[run] num_shards=${NUM_SHARDS}"
echo "[run] gpu_ids=${GPU_IDS}"
echo "[run] shard_max_parallel=${SHARD_MAX_PARALLEL}"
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

  shard_name="shard$(printf '%02d' "$idx")"
  log_file="${RUN_LOG_ROOT}/${shard_name}.log"

  echo "[launch] ${shard_name} gpu=${gpu} config=${shard_cfg}"
  CUDA_VISIBLE_DEVICES="$gpu" \
  PYTHON_BIN="$PYTHON_BIN" \
  SKIP_DOWNLOAD=1 \
  MAX_PARALLEL="$SHARD_MAX_PARALLEL" \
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

BASE_OUTPUTS_ROOT="$($PYTHON_BIN - "$BASE_CONFIG" <<'PY'
import json
import pathlib
import sys

cfg_path = pathlib.Path(sys.argv[1]).resolve()
cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
suite_root = pathlib.Path.cwd().resolve()
print((suite_root / cfg["outputs_root"]).resolve())
PY
)"

MERGED_MANIFEST="${BASE_OUTPUTS_ROOT}/manifest_merged_from_shards.json"

echo "[aggregate] consolidating shard runs into ${BASE_OUTPUTS_ROOT}/runs"
echo "[aggregate] merging shard manifests -> ${MERGED_MANIFEST}"
set +e
"$PYTHON_BIN" - "$BASE_CONFIG" "$NUM_SHARDS" "$MERGED_MANIFEST" <<'PY'
import json
import pathlib
import shutil
import sys

cfg_path = pathlib.Path(sys.argv[1]).resolve()
num_shards = int(sys.argv[2])
merged_manifest = pathlib.Path(sys.argv[3]).resolve()
suite_root = pathlib.Path.cwd().resolve()
base_stem = cfg_path.stem
base_cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
base_outputs_root = (suite_root / base_cfg["outputs_root"]).resolve()
base_runs_root = (base_outputs_root / "runs").resolve()

# Rebuild merged runs folder from shard outputs so a single output folder can be downloaded.
if base_runs_root.exists():
    shutil.rmtree(base_runs_root)
base_runs_root.mkdir(parents=True, exist_ok=True)

all_rows = []
moved_runs = 0
removed_shard_dirs = 0
for idx in range(1, num_shards + 1):
    shard_cfg = suite_root / "configs" / "shards" / f"{base_stem}_shard{idx:02d}.json"
    if not shard_cfg.exists():
        raise FileNotFoundError(f"Missing shard config: {shard_cfg}")

    shard_cfg_data = json.loads(shard_cfg.read_text(encoding='utf-8'))
    shard_outputs_root = (suite_root / shard_cfg_data["outputs_root"]).resolve()
    shard_manifest = shard_outputs_root / "manifest.json"
    if not shard_manifest.exists():
        raise FileNotFoundError(f"Missing shard manifest: {shard_manifest}")

    rows = json.loads(shard_manifest.read_text(encoding='utf-8'))

    for row in rows:
        src_run_dir = pathlib.Path(row["out_dir"]).resolve()
        if not src_run_dir.exists():
            raise FileNotFoundError(f"Missing run dir: {src_run_dir}")

        dst_run_dir = (base_runs_root / src_run_dir.name).resolve()
        if dst_run_dir.exists():
            if dst_run_dir.is_dir():
                shutil.rmtree(dst_run_dir)
            else:
                dst_run_dir.unlink()

        shutil.move(str(src_run_dir), str(dst_run_dir))

        item = dict(row)
        item["out_dir"] = str(dst_run_dir)
        all_rows.append(item)
        moved_runs += 1

    if shard_outputs_root != base_outputs_root and shard_outputs_root.exists():
        shutil.rmtree(shard_outputs_root, ignore_errors=True)
        removed_shard_dirs += 1

merged_manifest.parent.mkdir(parents=True, exist_ok=True)
merged_manifest.write_text(json.dumps(all_rows, indent=2), encoding='utf-8')
print(f"[aggregate] merged rows={len(all_rows)}")
print(f"[aggregate] moved runs={moved_runs}")
print(f"[aggregate] cleaned shard output dirs={removed_shard_dirs}")
print(f"[aggregate] manifest={merged_manifest}")
PY
merge_rc=$?
set -e

if [[ "$merge_rc" -ne 0 ]]; then
  echo "[error] failed to merge shard manifests"
  exit 1
fi

echo "[aggregate] writing final combined summary to ${BASE_OUTPUTS_ROOT}"
set +e
"$PYTHON_BIN" scripts/aggregate_outputs.py \
  --config "$BASE_CONFIG" \
  --manifest "$MERGED_MANIFEST" \
  | tee "${RUN_LOG_ROOT}/aggregate_merged.log"
agg_rc=$?
set -e

if [[ "$agg_rc" -ne 0 ]]; then
  echo "[error] combined aggregation failed. log=${RUN_LOG_ROOT}/aggregate_merged.log"
  exit 1
fi

echo "[done] all shard runs completed successfully"
echo "[done] logs: ${RUN_LOG_ROOT}"
echo "[done] merged summary: ${BASE_OUTPUTS_ROOT}/RESULTS_SUMMARY.md"
