#!/usr/bin/env bash
# download_data.sh — Download datasets needed for the current run.
# Usage:
#   bash scripts/download_data.sh [DATA_ROOT]
#   bash scripts/download_data.sh [DATA_ROOT] --config configs/suite_config_final.json
#   bash scripts/download_data.sh [DATA_ROOT] --datasets mnist,cifar10

set -euo pipefail

DATA_ROOT="./data"
DATA_ROOT_EXPLICIT="0"
CONFIG_PATH=""
DATASETS_CSV="${DATASETS:-}"
ALLOW_INSECURE_SSL_DOWNLOAD="${ALLOW_INSECURE_SSL_DOWNLOAD:-0}"
DATASET_DOWNLOAD_RETRIES="${DATASET_DOWNLOAD_RETRIES:-2}"

if [[ $# -gt 0 ]] && [[ "$1" != --* ]]; then
    DATA_ROOT="$1"
    DATA_ROOT_EXPLICIT="1"
    shift
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            if [[ $# -lt 2 ]]; then
                echo "[error] --config requires a value"
                exit 1
            fi
            CONFIG_PATH="$2"
            shift 2
            ;;
        --datasets)
            if [[ $# -lt 2 ]]; then
                echo "[error] --datasets requires a value"
                exit 1
            fi
            DATASETS_CSV="$2"
            shift 2
            ;;
        *)
            echo "[error] unknown argument: $1"
            exit 1
            ;;
    esac
done

if [[ -n "$CONFIG_PATH" ]] && [[ ! -f "$CONFIG_PATH" ]]; then
    echo "[error] config not found: $CONFIG_PATH"
    exit 1
fi

if [[ "$DATA_ROOT_EXPLICIT" != "1" ]] && [[ -n "$CONFIG_PATH" ]]; then
    DATA_ROOT="$(python3 - "$CONFIG_PATH" <<'PY'
import json
import pathlib
import sys

cfg_path = pathlib.Path(sys.argv[1]).resolve()
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
data_root_raw = pathlib.Path(str(cfg.get("data_root", "./data")))

suite_root = None
for parent in [cfg_path.parent, *cfg_path.parents]:
    if (parent / "scripts").is_dir() and (parent / "trainers").is_dir():
        suite_root = parent.resolve()
        break

if suite_root is None:
    suite_root = pathlib.Path.cwd().resolve()

data_root = data_root_raw if data_root_raw.is_absolute() else (suite_root / data_root_raw).resolve()
print(str(data_root))
PY
)"
fi

normalize_dataset_name() {
    local raw normalized
    raw="$1"
    normalized="$(echo "$raw" | tr '[:upper:]' '[:lower:]' | xargs)"
    case "$normalized" in
        "") echo "" ;;
        mnist) echo "mnist" ;;
        fashion_mnist|fashion-mnist|fashionmnist) echo "fashion_mnist" ;;
        cifar10|cifar-10|cifar) echo "cifar10" ;;
        svhn) echo "svhn" ;;
        celeba|celeb_a) echo "celeba" ;;
        tiny_imagenet|tiny-imagenet|tinyimagenet|tiny-imagenet-200) echo "tiny_imagenet" ;;
        *) echo "$normalized" ;;
    esac
}

contains_dataset() {
    local target="$1"
    shift
    local item
    for item in "$@"; do
        if [[ "$item" == "$target" ]]; then
            return 0
        fi
    done
    return 1
}

if [[ -z "$DATASETS_CSV" ]] && [[ -n "$CONFIG_PATH" ]]; then
    DATASETS_CSV="$(python3 - "$CONFIG_PATH" <<'PY'
import json
import pathlib
import sys

cfg_path = pathlib.Path(sys.argv[1]).resolve()
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
datasets = cfg.get("datasets", [])
if not isinstance(datasets, list):
    raise SystemExit("config key 'datasets' must be a list")
print(",".join(str(x) for x in datasets))
PY
)"
fi

declare -a TARGET_DATASETS
if [[ -n "$DATASETS_CSV" ]]; then
    IFS=',' read -r -a raw_list <<< "$DATASETS_CSV"
    TARGET_DATASETS=()
    for raw in "${raw_list[@]}"; do
        name="$(normalize_dataset_name "$raw")"
        if [[ -z "$name" ]]; then
            continue
        fi
        if ! contains_dataset "$name" "${TARGET_DATASETS[@]}"; then
            TARGET_DATASETS+=("$name")
        fi
    done
else
    # Backward-compatible fallback: no filter means previous "download all" behavior.
    TARGET_DATASETS=(mnist fashion_mnist cifar10 svhn celeba tiny_imagenet)
fi

if [[ "${#TARGET_DATASETS[@]}" -eq 0 ]]; then
    echo "[error] no target datasets resolved"
    exit 1
fi

for name in "${TARGET_DATASETS[@]}"; do
    case "$name" in
        mnist|fashion_mnist|cifar10|svhn|celeba|tiny_imagenet)
            ;;
        *)
            echo "[error] unsupported dataset in request/config: $name"
            exit 1
            ;;
    esac
done

mkdir -p "$DATA_ROOT"

echo "============================================"
echo " Dataset Downloader"
echo " DATA_ROOT = $DATA_ROOT"
echo " ALLOW_INSECURE_SSL_DOWNLOAD = $ALLOW_INSECURE_SSL_DOWNLOAD"
echo " DATASET_DOWNLOAD_RETRIES = $DATASET_DOWNLOAD_RETRIES"
echo " TARGET_DATASETS = ${TARGET_DATASETS[*]}"
echo "============================================"

# --- 1. Torchvision auto-download datasets ---
TV_DATASETS=()
for ds in mnist fashion_mnist cifar10 svhn; do
    if contains_dataset "$ds" "${TARGET_DATASETS[@]}"; then
        TV_DATASETS+=("$ds")
    fi
done

if [[ "${#TV_DATASETS[@]}" -gt 0 ]]; then
    TV_DATASETS_CSV="$(IFS=,; echo "${TV_DATASETS[*]}")"
    echo ""
    echo "[1/3] Downloading torchvision datasets..."
    TV_DATASETS_CSV="$TV_DATASETS_CSV" DATA_ROOT="$DATA_ROOT" python3 - <<'PY'
import os
import shutil
import ssl
from pathlib import Path

import torchvision


def cleanup_cifar10(root: Path) -> None:
    for name in [
        "cifar-10-batches-py",
        "cifar-10-python.tar.gz",
        "cifar-10-python.tar.gz.tmp",
    ]:
        target = root / name
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists():
            target.unlink()


def download_once(ds: str, root: str) -> None:
    if ds == "mnist":
        torchvision.datasets.MNIST(root=root, train=True, download=True)
    elif ds == "fashion_mnist":
        torchvision.datasets.FashionMNIST(root=root, train=True, download=True)
    elif ds == "cifar10":
        torchvision.datasets.CIFAR10(root=root, train=True, download=True)
    elif ds == "svhn":
        torchvision.datasets.SVHN(root=root, split="train", download=True)


def validate_once(ds: str, root: str) -> int:
    if ds == "mnist":
        d = torchvision.datasets.MNIST(root=root, train=True, download=False)
    elif ds == "fashion_mnist":
        d = torchvision.datasets.FashionMNIST(root=root, train=True, download=False)
    elif ds == "cifar10":
        d = torchvision.datasets.CIFAR10(root=root, train=True, download=False)
    elif ds == "svhn":
        d = torchvision.datasets.SVHN(root=root, split="train", download=False)
    else:
        raise ValueError(f"Unsupported dataset for validation: {ds}")
    _ = d[0]
    return len(d)


flag = os.environ.get("ALLOW_INSECURE_SSL_DOWNLOAD", "0").strip().lower()
if flag in ("1", "true", "yes", "on"):
    ssl._create_default_https_context = ssl._create_unverified_context
    print("  [WARN] SSL verification disabled for dataset download (opt-in fallback).")

root_str = os.environ["DATA_ROOT"]
root = Path(root_str).resolve()
targets = [x for x in os.environ.get("TV_DATASETS_CSV", "").split(",") if x]
retries = max(1, int(os.environ.get("DATASET_DOWNLOAD_RETRIES", "2")))

for ds in targets:
    title = {
        "mnist": "MNIST",
        "fashion_mnist": "FashionMNIST",
        "cifar10": "CIFAR-10",
        "svhn": "SVHN",
    }[ds]
    print(f"  -> {title}...")
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            download_once(ds, root_str)
            count = validate_once(ds, root_str)
            print(f"     [OK] {title} ready (n={count}, attempt={attempt}/{retries})")
            last_error = None
            break
        except Exception as e:
            last_error = e
            print(f"     [WARN] {title} validation failed (attempt={attempt}/{retries}): {e}")
            if ds == "cifar10":
                print("     [info] cleaning CIFAR-10 artifacts and retrying...")
                cleanup_cifar10(root)
            if attempt == retries:
                raise

    if last_error is not None:
        raise last_error

print("  [OK] Torchvision datasets ready.")
PY
else
    echo ""
    echo "[1/3] Torchvision datasets skipped (not requested)"
fi

# --- 2. CelebA ---
echo ""
if contains_dataset "celeba" "${TARGET_DATASETS[@]}"; then
    echo "[2/3] CelebA..."
    CELEBA_DIR="$DATA_ROOT/celeba"
    if [ -d "$CELEBA_DIR/img_align_celeba" ]; then
        echo "  [SKIP] CelebA already exists at $CELEBA_DIR"
    else
        echo "  Attempting torchvision download (may fail due to Google Drive limits)..."
        python3 -c "
import torchvision, sys
import os, ssl
flag = os.environ.get('ALLOW_INSECURE_SSL_DOWNLOAD', '0').strip().lower()
if flag in ('1', 'true', 'yes', 'on'):
    ssl._create_default_https_context = ssl._create_unverified_context
    print('  [WARN] SSL verification disabled for dataset download (opt-in fallback).')
try:
    torchvision.datasets.CelebA(root='$DATA_ROOT', split='train', download=True)
    print('  [OK] CelebA downloaded via torchvision.')
except Exception as e:
    print(f'  [WARN] torchvision CelebA download failed: {e}')
    print('  Manual download required:')
    print('    1. Download from https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8')
    print('    2. Extract to $DATA_ROOT/celeba/img_align_celeba/')
    sys.exit(1)
" || true
    fi
else
    echo "[2/3] CelebA skipped (not requested)"
fi

# --- 3. Tiny ImageNet ---
echo ""
if contains_dataset "tiny_imagenet" "${TARGET_DATASETS[@]}"; then
    echo "[3/3] Tiny ImageNet..."
    TINY_DIR="$DATA_ROOT/tiny-imagenet-200"
    if [ -d "$TINY_DIR/train" ]; then
        echo "  [SKIP] Tiny ImageNet already exists at $TINY_DIR"
    else
        echo "  Downloading Tiny ImageNet (~237MB)..."
        wget -q --show-progress -O "$DATA_ROOT/tiny-imagenet-200.zip" \
            "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
        echo "  Extracting..."
        unzip -q "$DATA_ROOT/tiny-imagenet-200.zip" -d "$DATA_ROOT"
        rm "$DATA_ROOT/tiny-imagenet-200.zip"
        echo "  [OK] Tiny ImageNet ready at $TINY_DIR"
    fi
else
    echo "[3/3] Tiny ImageNet skipped (not requested)"
fi

echo ""
echo "============================================"
echo " All datasets ready!"
echo "============================================"
