# GAN-ATS Proof-of-Concept (PoC)

Minimal DCGAN on MNIST with an **Adaptive Temperature Scaling (ATS)** controller.  
Trains a generator / discriminator pair and exports 10,000 PNG samples for FID evaluation.

---

## Prerequisites

- Windows 10 / 11 with **Python 3.10+** installed and on PATH.
- An internet connection (first run downloads MNIST automatically).

---

## 1 – Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

---

## 2 – Install dependencies

```powershell
pip install -r requirements.txt
```

---

## 3 – Train and export samples

```powershell
python gan_ats.py --epochs 20 --seed 42
```

After training you will find:

| Path | Contents |
|------|----------|
| `runs_ats\` | Grid PNG images saved every epoch |
| `runs_ats\fid_samples\` | 10,000 individual PNGs `gen_00000.png` … `gen_09999.png` |
| `runs_ats\training_log.json` | Step-by-step T(t), S(t), losses |
| `runs_ats\checkpoint.pt` | Model checkpoint |

Additional flags:

```powershell
python tgan_ats.py --help
```

### 3b – Train Baseline (no ATS) for comparison

```powershell
python gan_ats.py --epochs 20 --seed 42 --no_ats `
    --out_dir runs_baseline
```

### 3c – Train on Fashion-MNIST

```powershell
python gan_ats.py --epochs 20 --seed 42 --dataset fashion `
    --out_dir runs_ats_fashion
```

---

## 4 – Evaluate FID

```powershell
python eval_fid.py `
    --gen_dir runs_ats\fid_samples `
    --limit 10000
```

The script caches the 10,000 MNIST test images under  
`runs_ats\mnist_test_cache\` on first run, then prints the FID score.

---

## 5 – Optional diversity metric

```powershell
python metrics_simple.py `
    --gen_dir runs_ats\fid_samples
```

Prints mean pairwise L2 diversity over a random subset of generated images.

---

## 6 – Visualise β(t) training dynamics

```powershell
# Single run
python plot_beta.py `
    --log_path runs_ats\training_log.json

# ATS vs Baseline comparison
python plot_beta.py `
    --log_path runs_ats\training_log.json `
    --compare runs_baseline\training_log.json
```

---

## 7 – Run full experiment suite

```powershell
# Full: 3 seeds × 2 datasets × {baseline, ATS} + τ×k sensitivity grid
python run_experiments.py --epochs 20

# Quick test (1 seed, no sensitivity):
python run_experiments.py --epochs 5 --quick

# Collect results only (after experiments have finished):
python run_experiments.py --collect_only
```

This produces a `results/` folder with FID scores, training logs, and an aggregated
summary table reporting mean ± std across seeds.

---

## Notes

- The discriminator outputs raw **logits** (no sigmoid); loss uses `BCEWithLogitsLoss`.
- The ATS controller monitors `S(t) = Var(D(G(z)))` and either anneals temperature or reheats it (with cooldown) to keep the training signal stable.
- See `Final.md` for the formal academic paper write-up.
- See `math_foundations.md` for detailed mathematical derivations.
- See `explain.md` for a highly intuitive project overview and explanation.
