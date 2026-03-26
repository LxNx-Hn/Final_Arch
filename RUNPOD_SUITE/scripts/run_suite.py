import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd):
    print("[run]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Run full RunPod GAN suite")
    parser.add_argument("--config", type=str, default="configs/suite_config.json")
    parser.add_argument("--quick", action="store_true", help="Run first dataset/model/seed only")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg_path = (root / args.config).resolve()

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    outputs_root = (root / cfg["outputs_root"]).resolve()
    runs_root = outputs_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    datasets = cfg["datasets"]
    models = cfg["models"]
    seeds = cfg["seeds"]

    if args.quick:
        datasets = datasets[:1]
        models = models[:1]
        seeds = seeds[:1]

    manifest = []
    for dataset in datasets:
        for model in models:
            for seed in seeds:
                run_name = f"{model}__{dataset}__seed{seed}"
                out_dir = runs_root / run_name
                out_dir.mkdir(parents=True, exist_ok=True)

                cmd = [
                    sys.executable,
                    str(root / "trainers" / "train_gan_family.py"),
                    "--config", str(cfg_path),
                    "--dataset", dataset,
                    "--model", model,
                    "--seed", str(seed),
                    "--out_dir", str(out_dir),
                ]
                run_cmd(cmd)
                manifest.append({
                    "dataset": dataset,
                    "model": model,
                    "seed": seed,
                    "out_dir": str(out_dir),
                })

    manifest_path = outputs_root / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    cmd = [
        sys.executable,
        str(root / "scripts" / "aggregate_outputs.py"),
        "--config", str(cfg_path),
        "--manifest", str(manifest_path),
    ]
    run_cmd(cmd)

    print("[done] suite complete")


if __name__ == "__main__":
    main()
