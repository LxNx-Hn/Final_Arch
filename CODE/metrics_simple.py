"""
metrics_simple.py – Optional diversity proxy metric for generated images.

Computes mean pairwise L2 distance over a random subset of generated images
as a lightweight diversity estimate (does not require a reference dataset).

Usage (Windows PowerShell)
--------------------------
  python Soommang_TDAN_PoC\\metrics_simple.py `
      --gen_dir Soommang_TDAN_PoC\\runs_vfls\\fid_samples
"""

import argparse
import os
import random

import numpy as np
from PIL import Image


def load_images_flat(directory: str, n: int) -> np.ndarray:
    """Load *n* random PNG images from *directory* and flatten to 1-D vectors."""
    files = sorted(f for f in os.listdir(directory) if f.endswith(".png"))
    if len(files) < n:
        raise SystemExit(
            f"Not enough images in {directory}: need {n}, found {len(files)}."
        )
    chosen = random.sample(files, n)
    vectors = []
    for fname in chosen:
        img = Image.open(os.path.join(directory, fname)).convert("L")
        vectors.append(np.array(img, dtype=np.float32).ravel())
    return np.stack(vectors, axis=0)  # (n, H*W)


def mean_pairwise_l2(vectors: np.ndarray) -> float:
    """Return mean pairwise L2 distance for an (n, d) array."""
    n = vectors.shape[0]
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += float(np.linalg.norm(vectors[i] - vectors[j]))
            count += 1
    return total / count if count > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description="Diversity proxy metric for generated images")
    parser.add_argument(
        "--gen_dir",
        type=str,
        required=True,
        help="Directory containing generated PNG images",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=200,
        help="Number of images to sample for diversity estimate (default: 200)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    gen_dir = os.path.abspath(args.gen_dir)
    if not os.path.isdir(gen_dir):
        raise SystemExit(f"Directory not found: {gen_dir}")

    print(f"[metrics_simple] Loading {args.n_samples} images from {gen_dir} …")
    vecs = load_images_flat(gen_dir, args.n_samples)

    print("[metrics_simple] Computing mean pairwise L2 distance …")
    diversity = mean_pairwise_l2(vecs)
    print(f"Mean pairwise L2 diversity = {diversity:.2f}  (higher → more diverse)")


if __name__ == "__main__":
    main()
