"""
eval_fid.py – Export MNIST test set to PNG cache and compute FID.

Usage (Windows PowerShell)
--------------------------
  python Soommang_TDAN_PoC\\eval_fid.py `
      --gen_dir Soommang_TDAN_PoC\\runs_vfls\\fid_samples `
      --limit 10000
"""

import argparse
import os

import torchvision
import torchvision.transforms as transforms
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CACHE = os.path.join(SCRIPT_DIR, "runs_vfls", "mnist_test_cache")


def export_test_images(cache_dir: str, limit: int = 10_000,
                       dataset_name: str = "mnist") -> str:
    """Save test images as PNGs and return the cache directory path."""
    os.makedirs(cache_dir, exist_ok=True)

    # Check if already cached
    existing = [f for f in os.listdir(cache_dir) if f.endswith(".png")]
    if len(existing) >= limit:
        print(f"[eval_fid] Cache already contains {len(existing)} images – skipping export.")
        return cache_dir

    DatasetClass = (torchvision.datasets.FashionMNIST
                    if dataset_name == "fashion"
                    else torchvision.datasets.MNIST)
    print(f"[eval_fid] Exporting {limit} {dataset_name} test images to {cache_dir} …")
    dataset = DatasetClass(
        root=os.path.join(SCRIPT_DIR, "data"),
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )
    for i in range(min(limit, len(dataset))):
        img_tensor, _ = dataset[i]
        arr = (img_tensor[0].numpy() * 255).clip(0, 255).astype("uint8")
        Image.fromarray(arr, mode="L").save(os.path.join(cache_dir, f"real_{i:05d}.png"))
    print(f"[eval_fid] Done. {min(limit, len(dataset))} images saved.")
    return cache_dir


def compute_fid(real_dir: str, gen_dir: str) -> float:
    """Compute FID between two directories of PNG images using torch-fidelity."""
    try:
        from torch_fidelity import calculate_metrics
    except ImportError as exc:
        raise SystemExit(
            "torch-fidelity is not installed. Run:\n  pip install torch-fidelity"
        ) from exc

    metrics = calculate_metrics(
        input1=real_dir,
        input2=gen_dir,
        fid=True,
        verbose=False,
    )
    return metrics["frechet_inception_distance"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate FID for GAN-VFLS PoC")
    parser.add_argument(
        "--gen_dir",
        type=str,
        required=True,
        help="Directory containing generated PNG images",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10_000,
        help="Number of real / fake images to use (default: 10000)",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Directory for cached test PNGs (auto-set if omitted)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="mnist",
        choices=["mnist", "fashion"],
        help="Dataset used for real images (default: mnist)",
    )
    args = parser.parse_args()

    # Auto-set cache dir based on dataset
    if args.cache_dir is None:
        args.cache_dir = os.path.join(
            SCRIPT_DIR, "runs_vfls", f"{args.dataset}_test_cache")

    gen_dir = os.path.abspath(args.gen_dir)
    if not os.path.isdir(gen_dir):
        raise SystemExit(f"Generated images directory not found: {gen_dir}")

    gen_images = sorted(f for f in os.listdir(gen_dir) if f.endswith(".png"))
    if len(gen_images) < args.limit:
        raise SystemExit(
            f"Expected at least {args.limit} images in {gen_dir}, "
            f"found {len(gen_images)}. Run gan_vfls.py first."
        )

    real_dir = export_test_images(args.cache_dir, limit=args.limit,
                                  dataset_name=args.dataset)

    print("[eval_fid] Computing FID (this may take a few minutes) …")
    fid = compute_fid(real_dir, gen_dir)
    print(f"FID = {fid:.4f}")


if __name__ == "__main__":
    main()
