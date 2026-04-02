#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

CONFIG="${1:-configs/suite_config_final.json}"
MAX_PARALLEL="${MAX_PARALLEL:-2}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
PRECHECK_SNGAN_CIFAR="${PRECHECK_SNGAN_CIFAR:-1}"
PRECHECK_SEED="${PRECHECK_SEED:-42}"
PRECHECK_FID_MIN="${PRECHECK_FID_MIN:-25}"
PRECHECK_FID_MAX="${PRECHECK_FID_MAX:-29}"
IGNORE_PRECHECK_FAIL="${IGNORE_PRECHECK_FAIL:-1}"

if [[ ! -f "$CONFIG" ]]; then
  echo "[error] config not found: $CONFIG"
  exit 1
fi

if [[ "$SKIP_DOWNLOAD" != "1" ]]; then
  bash scripts/download_data.sh ./data --config "$CONFIG"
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
suite_root = cfg_path.parent.parent
print((suite_root / cfg["outputs_root"]).resolve())
PY
)"

RUNS_ROOT="${OUTPUTS_ROOT}/runs"
mkdir -p "$RUNS_ROOT"

echo "[config]  $CFG_PATH"
echo "[outputs] $OUTPUTS_ROOT"
echo "[logs]    $LOG_ROOT"
echo "[parallel] MAX_PARALLEL=$MAX_PARALLEL"

if [[ "$PRECHECK_SNGAN_CIFAR" == "1" ]]; then
  PRECHECK_MODEL="sngan"
  PRECHECK_DATASET="cifar10"
  PRECHECK_RUN_NAME="${PRECHECK_MODEL}__${PRECHECK_DATASET}__seed${PRECHECK_SEED}"
  PRECHECK_OUT_DIR="${RUNS_ROOT}/${PRECHECK_RUN_NAME}"
  PRECHECK_LOG="${LOG_ROOT}/${PRECHECK_RUN_NAME}__precheck.log"

  mkdir -p "$PRECHECK_OUT_DIR"
  echo "[precheck] launch ${PRECHECK_RUN_NAME}"
  "$PYTHON_BIN" trainers/train_gan_family.py \
    --config "$CFG_PATH" \
    --dataset "$PRECHECK_DATASET" \
    --model "$PRECHECK_MODEL" \
    --seed "$PRECHECK_SEED" \
    --out_dir "$PRECHECK_OUT_DIR" \
    > "$PRECHECK_LOG" 2>&1

  if [[ ! -f "${PRECHECK_OUT_DIR}/run_log.json" ]]; then
    echo "[error] precheck run_log missing: ${PRECHECK_OUT_DIR}/run_log.json"
    exit 2
  fi

  PRECHECK_RESULT="$($PYTHON_BIN - "${PRECHECK_OUT_DIR}/run_log.json" "$PRECHECK_FID_MIN" "$PRECHECK_FID_MAX" <<'PY'
import json
import sys

run_log = json.loads(open(sys.argv[1], "r", encoding="utf-8").read())
fid = run_log.get("fid")
lo = float(sys.argv[2])
hi = float(sys.argv[3])

if not isinstance(fid, (int, float)):
    print("FAIL\tN/A")
elif lo <= float(fid) <= hi:
    print(f"PASS\t{float(fid):.4f}")
else:
    print(f"FAIL\t{float(fid):.4f}")
PY
)"

  IFS=$'\t' read -r PRECHECK_STATUS PRECHECK_FID <<< "$PRECHECK_RESULT"
  echo "[precheck] FID=${PRECHECK_FID} (target ${PRECHECK_FID_MIN}~${PRECHECK_FID_MAX})"

  if [[ "$PRECHECK_STATUS" != "PASS" ]]; then
    if [[ "$IGNORE_PRECHECK_FAIL" == "1" ]]; then
      echo "[precheck][warn] target range miss, but continuing due to IGNORE_PRECHECK_FAIL=1"
    else
      echo "[precheck][error] target range miss. stop here and tune optimizer (lr/beta1/n_critic) before full run."
      exit 2
    fi
  fi
fi

mapfile -t JOBS < <("$PYTHON_BIN" - "$CFG_PATH" "$RUNS_ROOT" "$PRECHECK_SNGAN_CIFAR" "$PRECHECK_SEED" <<'PY'
import itertools
import json
import pathlib
import sys

cfg = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
runs_root = pathlib.Path(sys.argv[2])
do_precheck = sys.argv[3] == "1"
precheck_seed = int(sys.argv[4])

for dataset, model, seed in itertools.product(cfg["datasets"], cfg["models"], cfg["seeds"]):
    if do_precheck and dataset == "cifar10" and model == "sngan" and int(seed) == precheck_seed:
        continue
    run_name = f"{model}__{dataset}__seed{seed}"
    out_dir = (runs_root / run_name).resolve()
    print(f"{dataset}\t{model}\t{seed}\t{out_dir}")
PY
)

echo "[jobs] queued=${#JOBS[@]} (precheck separate=${PRECHECK_SNGAN_CIFAR})"

active_jobs() {
  jobs -rp | wc -l | tr -d ' '
}

pids=()
for job in "${JOBS[@]}"; do
  IFS=$'\t' read -r dataset model seed out_dir <<< "$job"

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
done

fail=0
for pid in "${pids[@]}"; do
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
suite_root = cfg_path.parent.parent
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
