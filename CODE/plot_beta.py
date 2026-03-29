"""
plot_beta.py – Visualise β(t)/T(t) and S(t) curves from training logs.

Generates 4-panel plots of training dynamics:
  - Temperature T(t)
  - S(t) = Var(D(G(z))) with τ threshold line
  - Discriminator / Generator losses
  - β(t) = 1/T(t) (inverse temperature)

Usage (Windows PowerShell)
--------------------------
  # Single run
  python plot_beta.py --log_path runs_vfls/training_log.json

  # VFLS vs Baseline comparison
  python plot_beta.py `
      --log_path runs_vfls/training_log.json `
      --compare runs_baseline/training_log.json
"""

from __future__ import annotations   # Python 3.9 compatibility

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_log(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _smooth(values: list, window: int = 50) -> list:
    """Simple moving average for noisy curves."""
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid").tolist()


# ---------------------------------------------------------------------------
# Single-run plot
# ---------------------------------------------------------------------------

def plot_single(log: dict, out_path: str | None = None):
    """4-panel plot of T(t), S(t), losses, β(t) for one training run."""
    steps  = log["steps"]
    gs     = [s["global_step"] for s in steps]
    T_vals = [s["T"]     for s in steps]
    S_vals = [s["S_t"]   for s in steps]
    loss_D = [s["loss_D"] for s in steps]
    loss_G = [s["loss_G"] for s in steps]

    tau    = log["config"].get("vfls_tau", 0.8)
    mode   = "VFLS" if not log["config"].get("no_vfls", False) else "Baseline"
    dataset = log["config"].get("dataset", "mnist").upper()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"GAN-VFLS Training Dynamics  ({mode}, {dataset})", fontsize=14)

    # Temperature T(t)
    axes[0, 0].plot(gs, T_vals, color="tab:red", linewidth=0.5, alpha=0.4)
    gs_sm = gs[len(gs) - len(_smooth(T_vals)):]
    axes[0, 0].plot(gs_sm, _smooth(T_vals), color="tab:red", linewidth=1.5,
                    label="T(t) smoothed")
    axes[0, 0].set_title("Temperature T(t)")
    axes[0, 0].set_xlabel("Global Step")
    axes[0, 0].set_ylabel("T")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # S(t) = Var(D(G(z)))  — note: τ is now a *normalised* threshold (S/S̄)
    axes[0, 1].plot(gs, S_vals, color="tab:blue", linewidth=0.5, alpha=0.4)
    gs_sm = gs[len(gs) - len(_smooth(S_vals)):]
    axes[0, 1].plot(gs_sm, _smooth(S_vals), color="tab:blue", linewidth=1.5,
                    label="S(t) smoothed")
    axes[0, 1].set_title("S(t) = Var(D(G(z)))  [raw]")
    axes[0, 1].set_xlabel("Global Step")
    axes[0, 1].set_ylabel("S(t)")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    # τ annotation: shown as text since it is a normalised ratio, not an absolute value
    axes[0, 1].annotate(f"τ = {tau} (normalised S/S̄)",
                        xy=(0.02, 0.96), xycoords="axes fraction",
                        fontsize=9, color="red", va="top")

    # Losses
    axes[1, 0].plot(gs, loss_D, color="tab:orange", linewidth=0.3, alpha=0.3)
    axes[1, 0].plot(gs, loss_G, color="tab:green",  linewidth=0.3, alpha=0.3)
    gs_sm_d = gs[len(gs) - len(_smooth(loss_D)):]
    gs_sm_g = gs[len(gs) - len(_smooth(loss_G)):]
    axes[1, 0].plot(gs_sm_d, _smooth(loss_D), color="tab:orange",
                    linewidth=1.5, label="D loss")
    axes[1, 0].plot(gs_sm_g, _smooth(loss_G), color="tab:green",
                    linewidth=1.5, label="G loss")
    axes[1, 0].set_title("Losses")
    axes[1, 0].set_xlabel("Global Step")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # β(t) = 1/T(t)
    beta_vals = [1.0 / t if t > 0 else 0 for t in T_vals]
    axes[1, 1].plot(gs, beta_vals, color="tab:purple", linewidth=0.5, alpha=0.4)
    gs_sm = gs[len(gs) - len(_smooth(beta_vals)):]
    axes[1, 1].plot(gs_sm, _smooth(beta_vals), color="tab:purple",
                    linewidth=1.5, label="β(t) smoothed")
    axes[1, 1].set_title("β(t) = 1/T(t)  (Inverse Temperature)")
    axes[1, 1].set_xlabel("Global Step")
    axes[1, 1].set_ylabel("β")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"[plot_beta] Saved → {out_path}")
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Comparison plot (VFLS vs Baseline)
# ---------------------------------------------------------------------------

def plot_comparison(log_vfls: dict, log_baseline: dict,
                    out_path: str | None = None):
    """Side-by-side comparison of VFLS vs Baseline training dynamics."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    dataset = log_vfls["config"].get("dataset", "mnist").upper()
    fig.suptitle(f"VFLS vs Baseline Comparison  ({dataset})", fontsize=14)

    pairs = [
        (log_vfls,      "VFLS",      "tab:red"),
        (log_baseline, "Baseline", "tab:blue"),
    ]

    for log, label, color in pairs:
        steps  = log["steps"]
        gs     = [s["global_step"] for s in steps]
        T_vals = [s["T"]     for s in steps]
        S_vals = [s["S_t"]   for s in steps]
        loss_D = [s["loss_D"] for s in steps]
        loss_G = [s["loss_G"] for s in steps]

        gs_sm = gs[len(gs) - len(_smooth(T_vals)):]
        axes[0, 0].plot(gs_sm, _smooth(T_vals), color=color,
                        linewidth=1.5, label=label, alpha=0.9)

        gs_sm = gs[len(gs) - len(_smooth(S_vals)):]
        axes[0, 1].plot(gs_sm, _smooth(S_vals), color=color,
                        linewidth=1.5, label=label, alpha=0.9)

        gs_sm = gs[len(gs) - len(_smooth(loss_D)):]
        axes[1, 0].plot(gs_sm, _smooth(loss_D), color=color,
                        linewidth=1.5, label=f"{label} D", alpha=0.9)

        gs_sm = gs[len(gs) - len(_smooth(loss_G)):]
        axes[1, 1].plot(gs_sm, _smooth(loss_G), color=color,
                        linewidth=1.2, label=f"{label} G", alpha=0.9)

    tau = log_vfls["config"].get("vfls_tau", 0.8)
    axes[0, 1].annotate(f"τ = {tau} (normalised S/S̄)",
                        xy=(0.02, 0.96), xycoords="axes fraction",
                        fontsize=9, color="gray", va="top")

    titles = ["Temperature T(t)", "S(t) = Var(D(G(z)))",
              "Discriminator Loss", "Generator Loss"]
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Global Step")

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"[plot_beta] Saved → {out_path}")
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Plot GAN-VFLS training dynamics from training_log.json")
    parser.add_argument("--log_path", type=str, required=True,
                        help="Path to training_log.json (VFLS run)")
    parser.add_argument("--compare",  type=str, default=None,
                        help="Path to baseline training_log.json for comparison")
    parser.add_argument("--out",      type=str, default=None,
                        help="Output image path (auto-named if omitted)")
    args = parser.parse_args()

    log = load_log(args.log_path)

    if args.compare:
        log_baseline = load_log(args.compare)
        out = args.out or os.path.join(SCRIPT_DIR, "comparison.png")
        plot_comparison(log, log_baseline, out)
    else:
        out = args.out or os.path.join(SCRIPT_DIR, "training_dynamics.png")
        plot_single(log, out)


if __name__ == "__main__":
    main()
