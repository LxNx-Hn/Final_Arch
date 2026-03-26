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


def collect_runs(manifest):
    rows = []
    for m in manifest:
        run_dir = Path(m["out_dir"])
        log_path = run_dir / "run_log.json"
        rep_path = run_dir / "rep.png"
        if not log_path.exists():
            continue
        log = load_json(log_path)
        rows.append({
            "dataset": m["dataset"],
            "model": m["model"],
            "seed": m["seed"],
            "out_dir": str(run_dir),
            "rep_path": str(rep_path) if rep_path.exists() else None,
            "final_d_loss": log.get("final_d_loss"),
            "final_g_loss": log.get("final_g_loss"),
            "fid": log.get("fid"),
        })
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

        agg.append({
            "model": model,
            "dataset": dataset,
            "n": len(items),
            "final_d_loss_mean": mean([i["final_d_loss"] for i in items]),
            "final_g_loss_mean": mean([i["final_g_loss"] for i in items]),
            "fid_mean": mean([i["fid"] for i in items]),
        })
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


def write_md(agg, out_md: Path):
    lines = []
    lines.append("# RESULTS SUMMARY")
    lines.append("")
    lines.append("| Model | Dataset | n | D loss(mean) | G loss(mean) | FID(mean) |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    for r in agg:
        d = "N/A" if r["final_d_loss_mean"] is None else f"{r['final_d_loss_mean']:.4f}"
        g = "N/A" if r["final_g_loss_mean"] is None else f"{r['final_g_loss_mean']:.4f}"
        f = "N/A" if r["fid_mean"] is None else f"{r['fid_mean']:.4f}"
        lines.append(f"| {r['model']} | {r['dataset']} | {r['n']} | {d} | {g} | {f} |")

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
        for m in manifest:
            run_dir = Path(m["out_dir"])
            if run_dir.exists():
                shutil.rmtree(run_dir, ignore_errors=True)

    print(f"[aggregate] wrote {final_log}")
    print(f"[aggregate] wrote {final_png}")
    print(f"[aggregate] wrote {final_md}")


if __name__ == "__main__":
    main()
