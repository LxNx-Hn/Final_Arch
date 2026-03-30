"""
aggregate_outputs.py – Aggregate suite outputs with extended metrics.

Reads run_log.json from each run directory and produces:
  - final_log.json       : all runs + aggregated stats
  - final_montage.png    : visual grid of representative images
  - RESULTS_SUMMARY.md   : markdown table with all metrics
"""

import argparse
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps, ImageDraw


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


METRIC_KEYS = [
    "final_d_loss", "final_g_loss",
    "fid", "is_mean", "is_std",
    "kid_mean", "kid_std",
    "precision", "recall",
    "pixel_precision", "pixel_recall",
    "diversity_l2",
]


def collect_runs(manifest):
    rows = []
    for m in manifest:
        run_dir = Path(m["out_dir"])
        log_path = run_dir / "run_log.json"
        rep_path = run_dir / "rep.png"
        if not log_path.exists():
            continue
        log = load_json(log_path)
        row = {
            "dataset": m["dataset"],
            "model": m["model"],
            "seed": m["seed"],
            "out_dir": str(run_dir),
            "rep_path": str(rep_path) if rep_path.exists() else None,
        }
        for key in METRIC_KEYS:
            row[key] = log.get(key)
        rows.append(row)
    return rows


def aggregate_rows(rows):
    groups = defaultdict(list)
    for r in rows:
        key = (r["model"], r["dataset"])
        groups[key].append(r)

    agg = []
    for (model, dataset), items in sorted(groups.items()):
        def mean(values):
            vals = [v for v in values if isinstance(v, (int, float))]
            return sum(vals) / len(vals) if vals else None

        def std(values):
            vals = [v for v in values if isinstance(v, (int, float))]
            if len(vals) < 2:
                return None
            m = sum(vals) / len(vals)
            return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5

        entry = {
            "model": model,
            "dataset": dataset,
            "n": len(items),
        }
        for key in METRIC_KEYS:
            entry[f"{key}_mean"] = mean([i[key] for i in items])
            if len(items) > 1:
                entry[f"{key}_std"] = std([i[key] for i in items])

        agg.append(entry)
    return agg


def make_montage(rows, out_path: Path):
    images = []
    for r in rows:
        if r["rep_path"]:
            p = Path(r["rep_path"])
            if p.exists():
                img = Image.open(p).convert("RGB")
                img = ImageOps.fit(img, (256, 256))
                draw = ImageDraw.Draw(img)
                draw.rectangle((0, 220, 256, 256), fill=(0, 0, 0))
                label = f"{r['model']}|{r['dataset']}|s{r['seed']}"
                draw.text((6, 228), label, fill=(255, 255, 255))
                images.append(img)

    if not images:
        return

    cols = 6
    rows_n = math.ceil(len(images) / cols)
    canvas = Image.new("RGB", (cols * 256, rows_n * 256), (18, 18, 18))

    for i, img in enumerate(images):
        x = (i % cols) * 256
        y = (i // cols) * 256
        canvas.paste(img, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _fmt(val, std_val=None, decimals=4):
    """Format a metric value for markdown table with optional std."""
    if val is None:
        return "N/A"
    main = f"{val:.{decimals}f}"
    if std_val is not None and not math.isnan(std_val):
        return f"{main} ± {std_val:.{decimals}f}"
    return main


def write_md(agg, out_md: Path):
    lines = []
    lines.append("# RESULTS SUMMARY")
    lines.append("")
    lines.append(
        "| Model | Dataset | n "
        "| D loss | G loss "
        "| FID↓ | IS↑ | KID↓ "
        "| pxPrec↑ | pxRec↑ | Diversity |"
    )
    lines.append(
        "|---|---:|---:"
        "|---:|---:"
        "|---:|---:|---:"
        "|---:|---:|---:|"
    )

    for r in agg:
        cols = [
            r["model"],
            r["dataset"],
            str(r["n"]),
            _fmt(r.get("final_d_loss_mean"), r.get("final_d_loss_std")),
            _fmt(r.get("final_g_loss_mean"), r.get("final_g_loss_std")),
            _fmt(r.get("fid_mean"), r.get("fid_std"), 2),
            _fmt(r.get("is_mean_mean"), r.get("is_mean_std"), 2),
            _fmt(r.get("kid_mean_mean"), r.get("kid_mean_std"), 4),
            _fmt(r.get("pixel_precision_mean"), r.get("pixel_precision_std"), 4),
            _fmt(r.get("pixel_recall_mean"), r.get("pixel_recall_std"), 4),
            _fmt(r.get("diversity_l2_mean"), r.get("diversity_l2_std"), 2),
        ]
        lines.append("| " + " | ".join(cols) + " |")

    lines.append("")

    # Add per-dataset comparison tables
    datasets = sorted(set(r["dataset"] for r in agg))
    for ds in datasets:
        lines.append(f"## {ds}")
        lines.append("")
        lines.append(
            "| Model | FID↓ | IS↑ | KID↓ | pxPrec↑ | pxRec↑ |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        ds_rows = [r for r in agg if r["dataset"] == ds]
        # Sort by FID (best first)
        ds_rows.sort(key=lambda r: r.get("fid_mean") or float("inf"))
        for r in ds_rows:
            lines.append(
                f"| {r['model']} "
                f"| {_fmt(r.get('fid_mean'), r.get('fid_std'), 2)} "
                f"| {_fmt(r.get('is_mean_mean'), r.get('is_mean_std'), 2)} "
                f"| {_fmt(r.get('kid_mean_mean'), r.get('kid_mean_std'), 4)} "
                f"| {_fmt(r.get('pixel_precision_mean'), r.get('pixel_precision_std'), 4)} "
                f"| {_fmt(r.get('pixel_recall_mean'), r.get('pixel_recall_std'), 4)} |"
            )
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Aggregate suite outputs")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    args = parser.parse_args()

    cfg = load_json(Path(args.config))
    manifest = load_json(Path(args.manifest))

    rows = collect_runs(manifest)
    agg = aggregate_rows(rows)

    outputs_root = Path(cfg["outputs_root"]).resolve()
    final_log = outputs_root / "final_log.json"
    final_png = outputs_root / "final_montage.png"
    final_md = outputs_root / "RESULTS_SUMMARY.md"

    save_json(final_log, {"runs": rows, "aggregate": agg})
    make_montage(rows, final_png)
    write_md(agg, final_md)

    policy = cfg.get("artifact_policy", {})
    if policy.get("prune_run_dirs", False):
        expected_runs = len(manifest)
        collected_runs = len(rows)
        missing_fid = [r for r in rows if r.get("fid") is None]

        # Safety guard: keep run directories if aggregation is incomplete
        # or if FID is missing in any run, so debugging artifacts are preserved.
        if collected_runs != expected_runs:
            print(
                "[aggregate][skip-prune] "
                f"collected runs {collected_runs}/{expected_runs}; "
                "run dirs kept for inspection."
            )
        elif missing_fid:
            print(
                "[aggregate][skip-prune] "
                f"found {len(missing_fid)} run(s) with null FID; "
                "run dirs kept for inspection."
            )
        else:
            for m in manifest:
                run_dir = Path(m["out_dir"])
                if run_dir.exists():
                    shutil.rmtree(run_dir, ignore_errors=True)

    print(f"[aggregate] wrote {final_log}")
    print(f"[aggregate] wrote {final_png}")
    print(f"[aggregate] wrote {final_md}")


if __name__ == "__main__":
    main()
