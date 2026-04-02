#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import List


def split_even(items: List[str], n_shards: int) -> List[List[str]]:
    total = len(items)
    base = total // n_shards
    extra = total % n_shards

    chunks = []
    start = 0
    for idx in range(n_shards):
        size = base + (1 if idx < extra else 0)
        end = start + size
        chunks.append(items[start:end])
        start = end
    return chunks


def estimate_runs(cfg: dict) -> int:
    return len(cfg.get("datasets", [])) * len(cfg.get("models", [])) * len(cfg.get("seeds", []))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split a suite config into shard configs for multi-pod parallel runs."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Config path (absolute or relative to RUNPOD_SUITE root).",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        required=True,
        help="Number of shard configs to generate.",
    )
    parser.add_argument(
        "--split-key",
        choices=["models", "datasets"],
        default="models",
        help="Axis to split for shards.",
    )
    parser.add_argument(
        "--out-dir",
        default="configs/shards",
        help="Output directory for shard configs.",
    )
    args = parser.parse_args()

    if args.num_shards < 2:
        raise ValueError("--num-shards must be >= 2")

    root = Path(__file__).resolve().parents[1]

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (root / cfg_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    axis = cfg.get(args.split_key)

    if not isinstance(axis, list) or not axis:
        raise ValueError(f"Config key '{args.split_key}' must be a non-empty list")

    if len(axis) < args.num_shards:
        raise ValueError(
            f"Cannot split {args.split_key} length {len(axis)} into {args.num_shards} shards"
        )

    chunks = split_even(axis, args.num_shards)

    created = []
    for idx, chunk in enumerate(chunks, start=1):
        shard = dict(cfg)
        shard[args.split_key] = chunk

        suite_name = str(cfg.get("suite_name", cfg_path.stem))
        outputs_root = str(cfg.get("outputs_root", "./outputs"))

        shard["suite_name"] = f"{suite_name}_shard{idx:02d}"
        shard["outputs_root"] = f"{outputs_root}_shard{idx:02d}"

        shard_name = f"{cfg_path.stem}_shard{idx:02d}.json"
        shard_path = out_dir / shard_name
        shard_path.write_text(json.dumps(shard, indent=2), encoding="utf-8")
        created.append(shard_path)

    print(f"[ok] generated {len(created)} shard configs")
    for shard_path in created:
        shard_cfg = json.loads(shard_path.read_text(encoding="utf-8"))
        print(
            f"- {shard_path} | {args.split_key}={len(shard_cfg[args.split_key])} | "
            f"est_runs={estimate_runs(shard_cfg)}"
        )


if __name__ == "__main__":
    main()
