"""Automated 3-arm experiment runner for GAN-VFLS PoC.

Arms:
    - baseline (no VFLS)
    - fixed    (VFLS with T_min=1.0, anneal=0.995)
    - warmup   (fixed + initial warmup epochs)

After completion, collects FID scores and prints aggregate tables.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"


def run_training(*, epochs, dataset, seed, no_vfls, out_dir,
                 vfls_tau=0.8, vfls_k=5, vfls_cooldown=20,
                 vfls_scale_up_factor=1.3, vfls_scale_down_factor=0.995,
                 vfls_t_min=1.0, vfls_baseline_steps=50,
                 vfls_safe_zone=1.2, vfls_emergency_ratio=0.3,
                 vfls_warmup_epochs=0):
    """Run a single training experiment via subprocess."""
    cmd = [
        sys.executable, str(SCRIPT_DIR / "gan_vfls.py"),
        "--epochs", str(epochs),
        "--dataset", dataset,
        "--seed", str(seed),
        "--out_dir", str(out_dir),
        "--vfls_tau", str(vfls_tau),
        "--vfls_k", str(vfls_k),
        "--vfls_cooldown", str(vfls_cooldown),
        "--vfls_scale_up_factor", str(vfls_scale_up_factor),
        "--vfls_scale_down_factor", str(vfls_scale_down_factor),
        "--vfls_t_min", str(vfls_t_min),
        "--vfls_baseline_steps", str(vfls_baseline_steps),
        "--vfls_safe_zone", str(vfls_safe_zone),
        "--vfls_emergency_ratio", str(vfls_emergency_ratio),
        "--vfls_warmup_epochs", str(vfls_warmup_epochs),
    ]
    if no_vfls:
        cmd.append("--no_vfls")

    mode = "baseline" if no_vfls else "vfls"
    label = f"{mode}/{dataset}/seed{seed}"
    if not no_vfls:
        label += f"/tau{vfls_tau}_k{vfls_k}"

    print(f"\n{'=' * 60}")
    print(f"  EXPERIMENT: {label}")
    print(f"  Output:     {out_dir}")
    print(f"{'=' * 60}\n")

    subprocess.run(cmd, check=True)


def run_fid(gen_dir, dataset="mnist"):
    """Run FID evaluation and return the score (or None on failure)."""
    cmd = [
        sys.executable, str(SCRIPT_DIR / "eval_fid.py"),
        "--gen_dir", str(gen_dir),
        "--limit", "10000",
        "--dataset", dataset,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        for line in result.stdout.strip().split("\n"):
            if "FID" in line and "=" in line:
                return float(line.split("=")[1].strip())
    except (subprocess.CalledProcessError, ValueError):
        pass
    return None


def collect_results(manifest_path: Path):
    """Read experiment manifest and evaluate FID for each run."""
    if not manifest_path.exists():
        print(f"[collect] Manifest not found: {manifest_path}")
        return

    with open(manifest_path) as f:
        experiments = json.load(f)

    print(f"\n{'=' * 80}")
    print(f"  COLLECTING RESULTS  ({len(experiments)} experiments)")
    print(f"{'=' * 80}\n")

    summary = []
    for exp in experiments:
        fid_dir = Path(exp["out_dir"]) / "fid_samples"
        fid = None
        if fid_dir.exists():
            print(f"  Evaluating FID for {exp['out_dir']} ...")
            fid = run_fid(str(fid_dir), exp.get("dataset", "mnist"))
        exp["fid"] = fid
        summary.append(exp)

    # Print summary table
    print(f"\n{'=' * 80}")
    print(f"  RESULTS SUMMARY")
    print(f"{'=' * 80}")
    print(f"{'Mode':<12} {'Dataset':<10} {'Seed':<6} {'τ':<8} {'k':<4} {'FID':>10}")
    print("-" * 56)
    for s in summary:
        fid_str = f"{s['fid']:.2f}" if s["fid"] is not None else "N/A"
        tau_val = s.get("vfls_tau")
        k_val = s.get("vfls_k")
        tau_str = "-" if tau_val is None else str(tau_val)
        k_str = "-" if k_val is None else str(k_val)
        print(
            f"{s['mode']:<12} {s['dataset']:<10} {s['seed']:<6} "
            f"{tau_str:<8} {k_str:<4} {fid_str:>10}"
        )

    # Group by (mode, dataset) and compute mean ± std
    from collections import defaultdict
    groups = defaultdict(list)
    for s in summary:
        if s["mode"] in ("baseline", "fixed", "warmup") and s["fid"] is not None:
            groups[(s["mode"], s["dataset"])].append(s["fid"])

    if groups:
        print(f"\n{'=' * 80}")
        print(f"  AGGREGATED (mean ± std)")
        print(f"{'=' * 80}")
        print(f"{'Mode':<12} {'Dataset':<10} {'FID (mean±std)':>20} {'n':>4}")
        print("-" * 50)
        import numpy as np
        for (mode, dataset), fids in sorted(groups.items()):
            arr = np.array(fids)
            print(f"{mode:<12} {dataset:<10} "
                  f"{arr.mean():.2f} ± {arr.std():.2f}  "
                  f"{'':>4}{len(fids):>3}")

    # Save results
    results_path = RESULTS_DIR / "results_summary.json"
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[collect] Summary saved → {results_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run GAN-VFLS 3-arm experiment suite")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Training epochs per experiment")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456],
                        help="Random seeds for repeated experiments")
    parser.add_argument("--datasets", type=str, nargs="+",
                        default=["mnist", "fashion"],
                        help="Datasets to test")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: run only the first seed")
    parser.add_argument("--collect_only", action="store_true",
                        help="Only collect results (skip training)")
    parser.add_argument("--warmup_epochs", type=int, default=2,
                        help="Warmup epochs for warmup arm")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    manifest_path = RESULTS_DIR / "experiment_manifest.json"

    if args.collect_only:
        collect_results(manifest_path)
        return

    seeds = args.seeds[:1] if args.quick else args.seeds
    experiments = []

    # ---- 3-arm experiment ----
    print("\n" + "=" * 60)
    print("  3-ARM: baseline / fixed / warmup")
    print("=" * 60)

    variants = [
        {
            "name": "baseline",
            "no_vfls": True,
            "vfls_tau": None,
            "vfls_k": None,
            "vfls_t_min": None,
            "vfls_anneal_factor": None,
            "vfls_warmup_epochs": 0,
        },
        {
            "name": "fixed",
            "no_vfls": False,
            "vfls_tau": 0.8,
            "vfls_k": 5,
            "vfls_cooldown": 20,
            "vfls_scale_up_factor": 1.3,
            "vfls_scale_down_factor": 0.995,
            "vfls_t_min": 1.0,
            "vfls_baseline_steps": 50,
            "vfls_safe_zone": 1.2,
            "vfls_emergency_ratio": 0.3,
            "vfls_warmup_epochs": 0,
        },
        {
            "name": "warmup",
            "no_vfls": False,
            "vfls_tau": 0.8,
            "vfls_k": 5,
            "vfls_cooldown": 20,
            "vfls_scale_up_factor": 1.3,
            "vfls_scale_down_factor": 0.995,
            "vfls_t_min": 1.0,
            "vfls_baseline_steps": 50,
            "vfls_safe_zone": 1.2,
            "vfls_emergency_ratio": 0.3,
            "vfls_warmup_epochs": args.warmup_epochs,
        },
    ]

    for dataset in args.datasets:
        for seed in seeds:
            for v in variants:
                out_dir = RESULTS_DIR / f"{v['name']}_{dataset}_seed{seed}"

                run_training(
                    epochs=args.epochs,
                    dataset=dataset,
                    seed=seed,
                    no_vfls=v["no_vfls"],
                    out_dir=str(out_dir),
                    vfls_tau=v.get("vfls_tau", 0.8),
                    vfls_k=v.get("vfls_k", 5),
                    vfls_cooldown=v.get("vfls_cooldown", 20),
                    vfls_scale_up_factor=v.get("vfls_scale_up_factor", 1.3),
                    vfls_scale_down_factor=v.get("vfls_scale_down_factor", 0.995),
                    vfls_t_min=v.get("vfls_t_min", 1.0),
                    vfls_baseline_steps=v.get("vfls_baseline_steps", 50),
                    vfls_safe_zone=v.get("vfls_safe_zone", 1.2),
                    vfls_emergency_ratio=v.get("vfls_emergency_ratio", 0.3),
                    vfls_warmup_epochs=v.get("vfls_warmup_epochs", 0),
                )
                experiments.append({
                    "mode": v["name"],
                    "dataset": dataset,
                    "seed": seed,
                    "out_dir": str(out_dir),
                    "vfls_tau": v.get("vfls_tau"),
                    "vfls_k": v.get("vfls_k"),
                    "vfls_cooldown": v.get("vfls_cooldown"),
                    "vfls_scale_up_factor": v.get("vfls_scale_up_factor"),
                    "vfls_scale_down_factor": v.get("vfls_scale_down_factor"),
                    "vfls_t_min": v.get("vfls_t_min"),
                    "vfls_baseline_steps": v.get("vfls_baseline_steps"),
                    "vfls_safe_zone": v.get("vfls_safe_zone"),
                    "vfls_emergency_ratio": v.get("vfls_emergency_ratio"),
                    "vfls_warmup_epochs": v.get("vfls_warmup_epochs"),
                })

    # Save manifest
    with open(manifest_path, "w") as f:
        json.dump(experiments, f, indent=2)
    print(f"\n[run_experiments] Manifest saved → {manifest_path}")
    print(f"[run_experiments] Total experiments completed: {len(experiments)}")

    # Collect results
    print("\n[run_experiments] Collecting FID scores ...")
    collect_results(manifest_path)

    print(f"\nAll done! Next steps:")
    print(f"  1. Review results in {RESULTS_DIR / 'results_summary.json'}")
    print(f"  2. Visualise with:")
    print(f"       python {SCRIPT_DIR / 'plot_beta.py'} "
          f"--log_path <run_dir>/training_log.json")


if __name__ == "__main__":
    main()
