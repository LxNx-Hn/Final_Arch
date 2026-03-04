# Thesis – TDAN PoC: Adaptive Temperature Scaling for DCGAN

## Abstract

This proof-of-concept (PoC) implements a minimal Adaptive Temperature Scaling
(ATS) controller for a DCGAN trained on MNIST. The goal is to demonstrate that
dynamically adjusting the temperature of discriminator logits during generator
training can stabilise the adversarial game and maintain a useful gradient signal
throughout training.

---

## 1  Motivation

Standard GAN training is notoriously unstable. Two common failure modes are:

- **Mode collapse** – the generator maps many latent codes to the same few outputs.
- **Vanishing gradients** – when the discriminator becomes too confident, the
  generator receives near-zero gradient.

Temperature scaling of logits (`logit / T`) provides a lightweight knob:
increasing *T* softens the discriminator's output distribution, effectively
slowing it down; decreasing *T* sharpens it, giving the generator a harder target.

---

## 2  Method – Adaptive Temperature Scaling (ATS)

### 2.1  Training variance signal

At each generator step we compute

```
S(t) = Var_z [ D( G(z) ) ]
```

where the variance is taken over the mini-batch of fake samples. A low S(t)
indicates the discriminator assigns nearly identical logits to all generated
samples, which is a symptom of mode collapse or a saturated discriminator.

### 2.2  Update rule

```
if S(t) < τ  for k consecutive steps AND cooldown elapsed:
    T ← min(T × r_heat, T_max)    # reheat
else:
    T ← max(T × r_cool, T_min)    # anneal
```

Default hyper-parameters: `τ = 0.01`, `k = 5`, `cooldown = 20`,
`T_init = 1.0`, `T_min = 0.5`, `T_max = 2.0`,
`r_heat = 1.05`, `r_cool = 0.99`.

### 2.3  Application

The scaled logits are used **only** for the generator loss:

```python
logits_scaled = D(G(z)) / T
loss_G = BCEWithLogitsLoss(logits_scaled, ones)
```

The discriminator loss is computed from unscaled logits to avoid biasing its
decision boundary.

---

## 3  Architecture

| Component | Details |
|-----------|---------|
| Generator | 4-layer ConvTranspose2d, BatchNorm, ReLU, Tanh output |
| Discriminator | 4-layer Conv2d, BatchNorm, LeakyReLU, **no sigmoid** |
| Loss | `BCEWithLogitsLoss` (numerically stable) |
| Optimiser | Adam, lr=2e-4, β=(0.5, 0.999) |
| Dataset | MNIST 28×28 grayscale, normalised to [−1, 1] |

---

## 4  Evaluation

FID (Fréchet Inception Distance) is computed between:

- **Real set**: all 10,000 MNIST test images exported as individual PNGs.
- **Generated set**: 10,000 PNG images produced by the trained generator.

Both sets are processed by `torch-fidelity` which passes them through the
InceptionV3 network to extract feature statistics.

### 4.1  Experimental Design

| Factor | Values |
|--------|--------|
| Mode | Baseline (no ATS) vs ATS |
| Dataset | MNIST, Fashion-MNIST |
| Seeds | 42, 123, 456 |
| Epochs | 20 |
| Metrics | FID (↓), Mean Pairwise L2 (↑) |

All experiments are repeated with 3 seeds and report mean ± std.

### 4.2  Hyperparameter Sensitivity

The ATS controller has two key parameters:
- **τ** (variance threshold): tested at {0.001, 0.005, 0.01, 0.05, 0.1}
- **k** (consecutive steps): tested at {3, 5, 10}

### 4.3  β(t) Dynamics Visualisation

Training logs record T(t), S(t), and losses at every step, enabling:
- T(t) and β(t)=1/T(t) curves over training
- S(t) vs τ threshold visualisation
- Side-by-side ATS vs Baseline loss curves

Use `plot_beta.py` to generate these plots from `training_log.json`.

---

## 5  Reproducibility

```powershell
# 1. Create environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r Soommang_TDAN_PoC\requirements.txt

# 3a. Train ATS (20 epochs, seed=42)
python Soommang_TDAN_PoC\tgan_ats.py --epochs 20 --seed 42

# 3b. Train Baseline for comparison
python Soommang_TDAN_PoC\tgan_ats.py --epochs 20 --seed 42 --no_ats --out_dir Soommang_TDAN_PoC\runs_baseline

# 4. Evaluate FID
python Soommang_TDAN_PoC\eval_fid.py `
    --gen_dir Soommang_TDAN_PoC\runs_ats\fid_samples `
    --limit 10000

# 5. Visualise training dynamics
python Soommang_TDAN_PoC\plot_beta.py `
    --log_path Soommang_TDAN_PoC\runs_ats\training_log.json `
    --compare Soommang_TDAN_PoC\runs_baseline\training_log.json

# 6. (Optional) Diversity proxy
python Soommang_TDAN_PoC\metrics_simple.py `
    --gen_dir Soommang_TDAN_PoC\runs_ats\fid_samples

# 7. Run full experiment suite (3 seeds × 2 datasets × baseline/ATS + sensitivity)
python Soommang_TDAN_PoC\run_experiments.py --epochs 20
```

---

## 6  Limitations and Future Work

- **Dataset scale**: MNIST and Fashion-MNIST are relatively simple; more complex
  datasets (CIFAR-10, CelebA) would strengthen generalisation claims.
- **No class conditioning**: adding a conditional GAN variant (cGAN) would allow
  class-specific generation and more informative diversity metrics.
- **ATS on larger architectures**: the ATS controller has been validated on DCGAN;
  its hyper-parameters may require tuning for deeper architectures (StyleGAN, etc.).
- **Beta scaling**: an alternative formulation replaces `logit / T` with
  `logit × β` where `β = 1/T`, making the annealing schedule multiplicative in
  β-space—this is mathematically equivalent but may interact differently with
  optimiser momentum.
