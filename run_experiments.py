"""
run_experiments.py – Automated experiment runner for TDAN PoC.

Runs the full experiment matrix:
  Phase 1: Baseline vs ATS  × {MNIST, Fashion-MNIST} × {seed 42, 123, 456}
  Phase 2: Hyperparameter sensitivity (τ × k grid, MNIST, seed 42)

After completion, collects FID scores and produces a summary table.

Usage (Windows PowerShell)
--------------------------
  # Full suite (~12 experiments for Phase 1, 15 for Phase 2)
  python Soommang_TDAN_PoC\\run_experiments.py --epochs 20

  # Quick test (1 seed, no sensitivity)
  python Soommang_TDAN_PoC\\run_experiments.py --epochs 5 --quick

  # Collect results after experiments finish
  python Soommang_TDAN_PoC\\run_experiments.py --collect_only
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"


def run_training(*, epochs, dataset, seed, no_ats, out_dir,
                 ats_tau=0.01, ats_k=5):
    """Run a single training experiment via subprocess."""
    cmd = [
        sys.executable, str(SCRIPT_DIR / "tgan_ats.py"),
        "--epochs", str(epochs),
        "--dataset", dataset,
        "--seed", str(seed),
        "--out_dir", str(out_dir),
        "--ats_tau", str(ats_tau),
        "--ats_k", str(ats_k),
    ]
    if no_ats:
        cmd.append("--no_ats")

    mode = "baseline" if no_ats else "ats"
    label = f"{mode}/{dataset}/seed{seed}"
    if not no_ats:
        label += f"/tau{ats_tau}_k{ats_k}"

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
        fid_str = f"{s['fid']:.2f}" if s['fid'] is not None else "N/A"
        print(f"{s['mode']:<12} {s['dataset']:<10} {s['seed']:<6} "
              f"{s.get('ats_tau', '-'):<8} {s.get('ats_k', '-'):<4} {fid_str:>10}")

    # Group by (mode, dataset) and compute mean ± std
    from collections import defaultdict
    groups = defaultdict(list)
    for s in summary:
        if s["mode"] in ("baseline", "ats") and s["fid"] is not None:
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
        description="Run full TDAN experiment suite")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Training epochs per experiment")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456],
                        help="Random seeds for repeated experiments")
    parser.add_argument("--datasets", type=str, nargs="+",
                        default=["mnist", "fashion"],
                        help="Datasets to test")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: 1 seed, skip sensitivity analysis")
    parser.add_argument("--collect_only", action="store_true",
                        help="Only collect results (skip training)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    manifest_path = RESULTS_DIR / "experiment_manifest.json"

    if args.collect_only:
        collect_results(manifest_path)
        return

    seeds = args.seeds[:1] if args.quick else args.seeds
    experiments = []

    # ---- Phase 1: Baseline vs ATS ----
    print("\n" + "=" * 60)
    print("  PHASE 1: Baseline vs ATS comparison")
    print("=" * 60)

    for dataset in args.datasets:
        for seed in seeds:
            for no_ats in [True, False]:
                mode = "baseline" if no_ats else "ats"
                out_dir = RESULTS_DIR / f"{mode}_{dataset}_seed{seed}"

                run_training(
                    epochs=args.epochs,
                    dataset=dataset,
                    seed=seed,
                    no_ats=no_ats,
                    out_dir=str(out_dir),
                )
                experiments.append({
                    "mode": mode,
                    "dataset": dataset,
                    "seed": seed,
                    "out_dir": str(out_dir),
                    "ats_tau": 0.01,
                    "ats_k": 5,
                })

    # ---- Phase 2: Hyperparameter sensitivity ----
    if not args.quick:
        print("\n" + "=" * 60)
        print("  PHASE 2: Hyperparameter sensitivity (τ × k)")
        print("=" * 60)

        tau_values = [0.001, 0.005, 0.01, 0.05, 0.1]
        k_values = [3, 5, 10]
        sens_seed = seeds[0]

        for tau in tau_values:
            for k in k_values:
                # Skip default config (already run in Phase 1)
                if tau == 0.01 and k == 5:
                    continue
                out_dir = RESULTS_DIR / f"sens_tau{tau}_k{k}_seed{sens_seed}"
                run_training(
                    epochs=args.epochs,
                    dataset="mnist",
                    seed=sens_seed,
                    no_ats=False,
                    out_dir=str(out_dir),
                    ats_tau=tau,
                    ats_k=k,
                )
                experiments.append({
                    "mode": "sensitivity",
                    "dataset": "mnist",
                    "seed": sens_seed,
                    "out_dir": str(out_dir),
                    "ats_tau": tau,
                    "ats_k": k,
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
