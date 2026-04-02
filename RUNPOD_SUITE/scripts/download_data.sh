#!/usr/bin/env bash
# download_data.sh — Pre-download all datasets before training.
# Usage: bash scripts/download_data.sh [DATA_ROOT]
#
# Torchvision datasets (MNIST, FashionMNIST, CIFAR10, SVHN) auto-download
# via the training script. This script handles:
#   1. Triggering torchvision auto-downloads in advance
#   2. CelebA (which often fails from Google Drive)
#   3. Tiny ImageNet (manual wget)

set -euo pipefail

DATA_ROOT="${1:-./data}"
ALLOW_INSECURE_SSL_DOWNLOAD="${ALLOW_INSECURE_SSL_DOWNLOAD:-0}"
mkdir -p "$DATA_ROOT"

echo "============================================"
echo " Dataset Downloader"
echo " DATA_ROOT = $DATA_ROOT"
echo " ALLOW_INSECURE_SSL_DOWNLOAD = $ALLOW_INSECURE_SSL_DOWNLOAD"
echo "============================================"

# --- 1. Torchvision auto-download datasets ---
echo ""
echo "[1/3] Downloading torchvision datasets..."
python3 -c "
import torchvision
import os
import ssl

flag = os.environ.get('ALLOW_INSECURE_SSL_DOWNLOAD', '0').strip().lower()
if flag in ('1', 'true', 'yes', 'on'):
    ssl._create_default_https_context = ssl._create_unverified_context
    print('  [WARN] SSL verification disabled for dataset download (opt-in fallback).')

root = '$DATA_ROOT'
print('  -> MNIST...')
torchvision.datasets.MNIST(root=root, train=True, download=True)
print('  -> FashionMNIST...')
torchvision.datasets.FashionMNIST(root=root, train=True, download=True)
print('  -> CIFAR-10...')
torchvision.datasets.CIFAR10(root=root, train=True, download=True)
print('  -> SVHN...')
torchvision.datasets.SVHN(root=root, split='train', download=True)
print('  [OK] Torchvision datasets ready.')
"

# --- 2. CelebA ---
echo ""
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

# --- 3. Tiny ImageNet ---
echo ""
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

echo ""
echo "============================================"
echo " All datasets ready!"
echo "============================================"
