#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

CONFIG="${1:-configs/suite_config_final.json}"
MAX_PARALLEL="${MAX_PARALLEL:-2}"
PYTHON_BIN="${PYTHON_BIN:-}"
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

if [[ ! -f "$CONFIG" ]]; then
  echo "[error] config not found: $CONFIG"
  exit 1
fi

if [[ "$SKIP_DOWNLOAD" != "1" ]]; then
  bash scripts/download_data.sh --config "$CONFIG"
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_ROOT="./logs/final_${STAMP}"
mkdir -p "$LOG_ROOT"

CFG_PATH="$($PYTHON_BIN - "$CONFIG" <<'PY'
import pathlib
import sys

print(pathlib.Path(sys.argv[1]).resolve())
PY
)"

OUTPUTS_ROOT="$($PYTHON_BIN - "$CFG_PATH" <<'PY'
import json
import pathlib
import sys

cfg_path = pathlib.Path(sys.argv[1]).resolve()
cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
suite_root = pathlib.Path.cwd().resolve()
print((suite_root / cfg["outputs_root"]).resolve())
PY
)"

RUNS_ROOT="${OUTPUTS_ROOT}/runs"
mkdir -p "$RUNS_ROOT"

echo "[config]  $CFG_PATH"
echo "[outputs] $OUTPUTS_ROOT"
echo "[logs]    $LOG_ROOT"
echo "[parallel] MAX_PARALLEL=$MAX_PARALLEL"
JOBS_TSV="$(mktemp "${TMPDIR:-/tmp}/run_final_jobs.XXXXXX")"
trap 'rm -f "$JOBS_TSV"' EXIT

"$PYTHON_BIN" - "$CFG_PATH" "$RUNS_ROOT" <<'PY' > "$JOBS_TSV"
import itertools
import json
import pathlib
import sys

cfg = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
runs_root = pathlib.Path(sys.argv[2])

for dataset, model, seed in itertools.product(cfg["datasets"], cfg["models"], cfg["seeds"]):
    run_name = f"{model}__{dataset}__seed{seed}"
    out_dir = (runs_root / run_name).resolve()
    print(f"{dataset}\t{model}\t{seed}\t{out_dir}")
PY

  JOBS_COUNT="$(wc -l < "$JOBS_TSV" | tr -d ' ')"

  echo "[jobs] queued=${JOBS_COUNT}"

active_jobs() {
  jobs -rp | wc -l | tr -d ' '
}

pids=()
while IFS=$'\t' read -r dataset model seed out_dir; do
  if [[ -z "${dataset}" ]]; then
    continue
  fi

  while [[ "$(active_jobs)" -ge "$MAX_PARALLEL" ]]; do
    sleep 1
  done

  mkdir -p "$out_dir"
  run_name="${model}__${dataset}__seed${seed}"
  log_file="${LOG_ROOT}/${run_name}.log"

  echo "[launch] $run_name"
  "$PYTHON_BIN" trainers/train_gan_family.py \
    --config "$CFG_PATH" \
    --dataset "$dataset" \
    --model "$model" \
    --seed "$seed" \
    --out_dir "$out_dir" \
    > "$log_file" 2>&1 &
  pids+=("$!")
done < "$JOBS_TSV"

fail=0
for pid in ${pids+"${pids[@]}"}; do
  if ! wait "$pid"; then
    fail=1
  fi
done

if [[ "$fail" -ne 0 ]]; then
  echo "[error] one or more runs failed. Check logs in $LOG_ROOT"
  exit 1
fi

MANIFEST_PATH="${OUTPUTS_ROOT}/manifest.json"
"$PYTHON_BIN" - "$CFG_PATH" "$MANIFEST_PATH" <<'PY'
import itertools
import json
import pathlib
import sys

cfg_path = pathlib.Path(sys.argv[1]).resolve()
manifest_path = pathlib.Path(sys.argv[2]).resolve()
cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
suite_root = pathlib.Path.cwd().resolve()
outputs_root = (suite_root / cfg["outputs_root"]).resolve()

rows = []
for dataset, model, seed in itertools.product(cfg["datasets"], cfg["models"], cfg["seeds"]):
    run_name = f"{model}__{dataset}__seed{seed}"
    out_dir = (outputs_root / "runs" / run_name).resolve()
    rows.append(
        {
            "dataset": dataset,
            "model": model,
            "seed": seed,
            "out_dir": str(out_dir),
        }
    )

manifest_path.parent.mkdir(parents=True, exist_ok=True)
manifest_path.write_text(json.dumps(rows, indent=2), encoding='utf-8')
print(f"[manifest] wrote {manifest_path}")
PY

"$PYTHON_BIN" scripts/aggregate_outputs.py \
  --config "$CFG_PATH" \
  --manifest "$MANIFEST_PATH" \
  | tee "${LOG_ROOT}/aggregate.log"

echo "[done] final suite complete"
echo "[done] summary: ${OUTPUTS_ROOT}/RESULTS_SUMMARY.md"
