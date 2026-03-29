"""
eval_metrics_extended.py - Extended evaluation metrics for GAN samples.

Computes multiple metrics commonly used in GAN papers:
- FID (Frechet Inception Distance)
- IS (Inception Score)
- KID (Kernel Inception Distance)
- Precision / Recall (Sajjadi et al. style via torch-fidelity)
- Mean pairwise L2 diversity (simple proxy)

Usage (PowerShell)
------------------
python CODE/eval_metrics_extended.py `
  --gen_dir CODE/results/fixed_mnist_seed42/fid_samples `
  --dataset mnist `
  --limit 10000 `
  --out CODE/results/fixed_mnist_seed42/metrics_extended.json
"""

import argparse
import json
import os
import random

import numpy as np
import torch
from PIL import Image

from eval_fid import export_test_images


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _compute_pairwise_l2_diversity(gen_dir: str, n_samples: int, seed: int) -> float:
    files = sorted(f for f in os.listdir(gen_dir) if f.endswith(".png"))
    if not files:
        return 0.0
    n = min(n_samples, len(files))

    random.seed(seed)
    chosen = random.sample(files, n)

    vectors = []
    for fname in chosen:
        img = Image.open(os.path.join(gen_dir, fname)).convert("L")
        vectors.append(np.array(img, dtype=np.float32).ravel())
    vectors = np.stack(vectors, axis=0)

    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += float(np.linalg.norm(vectors[i] - vectors[j]))
            count += 1
    return total / count if count else 0.0


def _compute_torch_fidelity_metrics(
    real_dir: str,
    gen_dir: str,
    batch_size: int,
    skip_prc: bool,
):
    try:
        from torch_fidelity import calculate_metrics
    except ImportError as exc:
        raise SystemExit(
            "torch-fidelity is not installed. Run: pip install torch-fidelity"
        ) from exc

    kwargs = dict(
        input1=real_dir,
        input2=gen_dir,
        fid=True,
        isc=True,
        kid=True,
        prc=(not skip_prc),
        cuda=torch.cuda.is_available(),
        verbose=False,
        samples_shuffle=False,
        batch_size=batch_size,
    )
    return calculate_metrics(**kwargs)


def main():
    parser = argparse.ArgumentParser(description="Extended GAN metrics evaluator")
    parser.add_argument("--gen_dir", type=str, required=True,
                        help="Directory with generated PNG images")
    parser.add_argument("--dataset", type=str, default="mnist",
                        choices=["mnist", "fashion"],
                        help="Reference real dataset")
    parser.add_argument("--limit", type=int, default=10000,
                        help="Number of real/fake images to use")
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Cache directory for real test PNGs")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for feature extractor")
    parser.add_argument("--skip_prc", action="store_true",
                        help="Skip precision/recall if memory is limited")
    parser.add_argument("--n_diversity_samples", type=int, default=200,
                        help="Sample size for pairwise L2 diversity")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--out", type=str, default=None,
                        help="Optional JSON output path")
    args = parser.parse_args()

    gen_dir = os.path.abspath(args.gen_dir)
    if not os.path.isdir(gen_dir):
        raise SystemExit(f"Generated images directory not found: {gen_dir}")

    gen_images = sorted(f for f in os.listdir(gen_dir) if f.endswith(".png"))
    if len(gen_images) < args.limit:
        raise SystemExit(
            f"Expected at least {args.limit} images in {gen_dir}, found {len(gen_images)}"
        )

    if args.cache_dir is None:
        args.cache_dir = os.path.join(SCRIPT_DIR, "runs_vfls", f"{args.dataset}_test_cache")

    real_dir = export_test_images(args.cache_dir, limit=args.limit, dataset_name=args.dataset)

    print("[eval_metrics_extended] Computing FID/IS/KID/PRC...")
    metrics = _compute_torch_fidelity_metrics(
        real_dir=real_dir,
        gen_dir=gen_dir,
        batch_size=args.batch_size,
        skip_prc=args.skip_prc,
    )

    print("[eval_metrics_extended] Computing pairwise L2 diversity...")
    diversity = _compute_pairwise_l2_diversity(
        gen_dir=gen_dir,
        n_samples=args.n_diversity_samples,
        seed=args.seed,
    )

    out = {
        "dataset": args.dataset,
        "gen_dir": gen_dir,
        "n_images": args.limit,
        "fid": metrics.get("frechet_inception_distance"),
        "is_mean": metrics.get("inception_score_mean"),
        "is_std": metrics.get("inception_score_std"),
        "kid_mean": metrics.get("kernel_inception_distance_mean"),
        "kid_std": metrics.get("kernel_inception_distance_std"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "diversity_l2": diversity,
    }

    print("\n=== Extended Metrics ===")
    print(f"FID          : {out['fid']}")
    print(f"IS mean/std  : {out['is_mean']} / {out['is_std']}")
    print(f"KID mean/std : {out['kid_mean']} / {out['kid_std']}")
    print(f"Precision    : {out['precision']}")
    print(f"Recall       : {out['recall']}")
    print(f"Diversity L2 : {out['diversity_l2']}")

    if args.out:
        out_path = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[eval_metrics_extended] Saved: {out_path}")


if __name__ == "__main__":
    main()
