# Thermodynamics-Inspired Adaptive Temperature Scaling for GANs (TDAN)
## Pre-Thesis Report

---

## Abstract

This paper proposes an **Adaptive Temperature Scaling (ATS)** mechanism to address GAN training instability, specifically mode collapse and vanishing gradients. The core idea is simple: divide the discriminator's output logit by a temperature parameter $T$ to modulate the discriminator's confidence in real-time, thereby maintaining the quality of the learning signal received by the generator.

The design motivation originates from the label smoothing technique of Salimans et al. (2016). However, when formalising the approach mathematically, we discovered post-hoc that scaling logits by $1/T$ is mathematically equivalent to the **Boltzmann distribution** from statistical mechanics. This further revealed that monitoring the variance of discriminator outputs is theoretically grounded in the **Fluctuation-Response Theorem**. In other words, the thermodynamic framework was not the starting point of this design — it was discovered after the fact as a theoretical justification for an already-working mechanism.

This report describes the process chronologically: GAN instability background, comparison with nine prior works, ATS mechanism details, and experimental design. Experimental results are pending and marked as `[TBD]`.

---

## Chapter 1: Why GANs Are Unstable (Background)

### 1.1 GAN Fundamentals

**Goodfellow et al. (2014), "Generative Adversarial Nets"**

A GAN consists of two competing neural networks:

```
Generator G  : random noise z  →  fake image
Discriminator D : image input  →  real (1) / fake (0)
```

The objective function:

$$\min_G \max_D \; V(D,G) = \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$

The optimal discriminator satisfies:

$$D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_G(x)}$$

When the generator is perfect ($p_G = p_{\text{data}}$), the discriminator outputs $D^*(x) = 0.5$, meaning the generated images are indistinguishable from real ones.

---

### 1.2 Problem 1: Vanishing Gradients

When the discriminator learns to distinguish real from fake perfectly:

$$D(x_{\text{real}}) \approx 1.0, \quad D(G(z)) \approx 0.0$$

The generator's gradient vanishes:

$$\nabla_G \log(1 - D(G(z))) \approx 0$$

The more confident the discriminator, the weaker the learning signal for the generator. **Generator training stalls.**

---

### 1.3 Problem 2: Mode Collapse

Real data distribution $p_{\text{data}}$ has $K$ modes. Mode collapse occurs when the generator covers only $K' \ll K$ modes:

$$p_{\text{data}}(x) = \sum_{i=1}^{K} \pi_i \cdot \mathcal{N}(x;\, \mu_i,\, \Sigma_i)$$

```
Normal:      0, 1, 2, 3, 4, 5, 6, 7, 8, 9  (diverse)
Collapsed:   1, 1, 1, 1, 1, 1, 1, 1, 1, 1  (repeated)
```

The generator finds it optimal to focus on whichever output reliably fools the discriminator, choosing exploitation over exploration.

---

### 1.4 Problem 3: No Convergence Guarantee

**Mescheder et al. (2018), "Which Training Methods for GANs do actually Converge?"**

GAN training is a minimax game $\min_G \max_D V(D,G)$. Unlike standard minimisation, simultaneous gradient descent on both players is not guaranteed to converge:

$$\dot{\theta} = F(\theta) = \begin{pmatrix} -\nabla_G V \\ \nabla_D V \end{pmatrix}$$

When the Jacobian of $F$ has eigenvalues on the imaginary axis, the system oscillates or diverges. **GAN instability is not a bug — it is a structural property of the minimax game.**

---

## Chapter 2: Prior Work and Its Limitations

### 2.1 WGAN — Wasserstein GAN

**Arjovsky et al. (2017)**

**Problem addressed:** Jensen-Shannon Divergence becomes constant ($\log 2$) when the two distributions do not overlap, yielding zero gradient.

**Key idea:** Replace JSD with the Wasserstein distance (Earth Mover's Distance):

$$W(p, q) = \inf_{\gamma \in \Pi(p,q)} \mathbb{E}_{(x,y) \sim \gamma}[\|x - y\|]$$

Requires the critic to be 1-Lipschitz, enforced via **weight clipping**.

**Limitation:** Weight clipping causes gradient explosion or vanishing.

**Relation to ATS:** WGAN constrains discriminator weights; ATS scales the discriminator's output logits without touching weights. Both can be applied simultaneously.

---

### 2.2 WGAN-GP — Gradient Penalty

**Gulrajani et al. (2017)**

**Problem addressed:** Weight clipping degrades training.

**Key idea:** Replace weight clipping with a gradient penalty:

$$\mathcal{L}_{\text{GP}} = \lambda \cdot \mathbb{E}_{\hat{x}}\left[(\|\nabla_{\hat{x}} D(\hat{x})\|_2 - 1)^2\right]$$

where $\hat{x} = \epsilon x_{\text{real}} + (1-\epsilon) G(z)$, $\epsilon \sim \text{Uniform}[0,1]$.

**Limitation:** Requires an additional forward pass per step, increasing computation by ~1.5×.

**Relation to ATS:** WGAN-GP intervenes inside the discriminator (weight gradients); ATS intervenes after the discriminator (output logit scaling). The two methods target different points of intervention and can be combined.

---

### 2.3 Spectral Normalization

**Miyato et al. (2018)**

**Problem addressed:** More efficient way to enforce Lipschitz constraint than gradient penalty.

**Key idea:** Divide each weight matrix by its spectral norm (largest singular value):

$$W_{\text{SN}} = \frac{W}{\sigma(W)}, \quad \sigma(W) = \max_{\|h\|_2 \leq 1} \|Wh\|_2$$

This automatically keeps the discriminator's Lipschitz constant at 1, and is computed efficiently with a single power iteration step.

**Limitation:** Fixed structural constraint; cannot adapt dynamically during training.

**Relation to ATS:** SN constrains weights statically; ATS scales logits dynamically. They are orthogonal and can be used together.

---

### 2.4 Improved Techniques for Training GANs — Direct Predecessor

**Salimans et al. (2016)**

**Problem addressed:** GAN training instability in practice.

**Key ideas (multiple):**
- **One-sided Label Smoothing**: replace real label $1.0$ with $0.9$
- **Feature Matching**: generator matches discriminator intermediate statistics
- **Minibatch Discrimination**: batch-level diversity detection
- **Inception Score**: image quality evaluation metric

$$\mathcal{L}_D = -[0.9 \cdot \log D(x) + 0.0 \cdot \log(1 - D(G(z)))]$$

**Limitation:** Smoothing is fixed (always 0.9), regardless of training state.

**Relation to ATS — this is the direct conceptual ancestor:**

| Label Smoothing | ATS |
|----------------|-----|
| Fixed target: 0.9 | Dynamic logit scaling: $D(G(z))/T(t)$ |
| Applied uniformly always | Applied adaptively based on variance signal |
| No recovery mechanism | Reheating when collapse is detected |

**ATS is the adaptive, dynamic version of Label Smoothing.**

---

### 2.5 Mescheder et al. — Convergence Analysis

**Mescheder, Geiger & Nowozin (ICML 2018)**

**Problem addressed:** Theoretical understanding of when GAN training converges.

**Key idea:** Model GAN as a dynamical system; analyse Jacobian eigenvalues. Shows that simple simultaneous gradient descent fails to converge in many settings. Proposes the R1 gradient penalty:

$$\mathcal{L}_{R1} = \frac{\gamma}{2} \mathbb{E}_{x \sim p_{\text{data}}} \left[\|\nabla_x D(x)\|^2\right]$$

**Relation to ATS:** This paper provides the most direct theoretical justification for ATS. "GAN training is structurally non-convergent" implies that real-time intervention mechanisms are necessary — which is precisely what ATS provides.

---

### 2.6 PacGAN — Pack Discrimination

**Lin et al. (2018)**

**Problem addressed:** Discriminator cannot detect mode collapse from a single sample.

**Key idea:** Feed a pack of $m$ samples to the discriminator:

$$D_{\text{pack}}: (x_1, \ldots, x_m) \rightarrow [0, 1]$$

A collapsed generator produces packs of identical images, which are easy to identify as fake. Theoretically proved to eliminate mode collapse.

**Limitation:** Requires changing the discriminator architecture; $m$-fold memory increase.

**Relation to ATS:** PacGAN modifies the discriminator structure; ATS requires no structural change. ATS can be applied as a single line of code to any existing GAN.

---

### 2.7 Diffusion-GAN — Noise Augmentation for Distribution Overlap

**Wang, Zheng, He, Chen & Zhou (ICLR 2023), "Diffusion-GAN: Training GANs with Diffusion"**

**Problem addressed:** GAN training instability caused by the disjoint supports of the real and generated distributions. When $p_{data}$ and $p_G$ overlap little, the discriminator trivially separates them, producing vanishing gradients for the generator.

**Key idea:** Apply a forward diffusion noising process to both real and generated images before feeding them to the discriminator:

$$x_t = \sqrt{\bar{\alpha}_t} \cdot x + \sqrt{1-\bar{\alpha}_t} \cdot \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I)$$

At high noise levels the two distributions overlap significantly, providing useful gradient signal. The noise magnitude is annealed during training so the discriminator gradually sees cleaner images.

**Limitation:** Requires designing a noise schedule (additional hyperparameter $\bar{\alpha}_t$); adds per-step noising computation to every training iteration.

**Relation to ATS:**

| Dimension | Diffusion-GAN | ATS |
|-----------|---------------|-----|
| Architecture change | None | None |
| Intervention level | Input data (noising) | Loss function (logit scaling) |
| Additional hyperparameters | Noise schedule $\bar{\alpha}_t$ | Single scalar $T$ |
| Extra compute | Yes (noising step) | Negligible |
| Goal | Soften discriminator confidence | Soften discriminator confidence |

Both methods share the same high-level objective — preventing the discriminator from becoming too confident — and neither requires structural modification of the GAN. The key difference is *where* they intervene: Diffusion-GAN operates at the data level, while ATS operates at the loss level with near-zero overhead.

---

### 2.8 DDGAN — Denoising Diffusion GANs

**Xiao, Kreis & Vahdat (ICLR 2022)**

**Problem addressed:** The generative learning trilemma — quality, diversity, and speed cannot all be achieved simultaneously.

**Key idea:** Use a GAN to model each reverse diffusion step:

$$p_\theta(x_{t-1} | x_t) \approx \int q(x_{t-1} | x_t, x_0) q(x_0 | x_t) dx_0$$

Achieves diffusion-level quality and diversity at GAN-level speed.

**Limitation:** Complex architecture, high training cost, many hyperparameters.

**Relation to ATS:** DDGAN replaces the architecture entirely; ATS adds a single temperature parameter to an existing DCGAN. For the low-resource proof-of-concept setting of this work, DDGAN serves as a future direction rather than a direct competitor.

---

### 2.9 DynGAN — Closest Prior Work

**Luo & Yang (IEEE TPAMI 2024)**

**Problem addressed:** Mode collapse detection and recovery after collapse has occurred.

**Key idea:**
1. Analyse discriminator outputs to detect which modes are missing
2. Cluster training data to identify under-represented modes
3. Re-train with a conditional GAN to fill missing modes
4. Progressively cover all modes

**Relation to ATS — the most similar prior work:**

| Dimension | DynGAN | ATS |
|-----------|--------|-----|
| Detection signal | D output distribution | $\text{Var}[D(G(z))]$ |
| Intervention | Data redistribution + re-training | Temperature scaling |
| Level | Data level | Loss level |
| Requires mode count | Yes | No |
| Architecture change | Conditional GAN | None |
| Ease of application | New pipeline | One line of code |

Both methods monitor discriminator outputs to detect mode collapse; the critical difference is how they respond.

---

### 2.10 Summary: Common Pattern and Gap

| Category | Method | Intervention Point |
|----------|--------|--------------------|
| Distance function | WGAN, WGAN-GP | Discriminator objective |
| Weight constraint | Spectral Norm | Discriminator weights |
| Output softening | Label Smoothing | Target labels (fixed) |
| Architecture change | PacGAN, DDGAN | D/G architecture |
| Noise augmentation | Diffusion-GAN | Input data (noising) |
| Data restructuring | DynGAN | Training data distribution |
| **Dynamic logit scaling** | **ATS (this work)** | **Generator loss input (adaptive)** |

**Gap:** No prior method dynamically adjusts the discriminator's output signal in real time without modifying the discriminator architecture.

---

## Chapter 3: The ATS Idea — "Leave the Structure Alone, Only Scale the Logits"

### 3.1 Reframing the Problem

All instability problems share a common root:

```
Vanishing gradient:  D(G(z)) ≈ 0  →  loss_G ≈ 0  →  generator stalls
Mode collapse:       Var[D(G(z))] ≈ 0  →  all images look identical to D
```

**New question:** Can we fix this by only adjusting the signal the discriminator sends to the generator, without touching discriminator weights or architecture?

---

### 3.2 Inspiration: Label Smoothing → Temperature Scaling

Label Smoothing works by preventing the discriminator from being overconfident. What if instead of fixing the target label, we scale the logit?

$$\text{logit\_scaled} = \frac{D(G(z))}{T}$$

By the sigmoid property:

$$\sigma\!\left(\frac{\ell}{T}\right) = \frac{1}{1 + e^{-\ell/T}}$$

- $T > 1$: output moves toward 0.5 (lower confidence)
- $T < 1$: output moves toward 0 or 1 (higher confidence)

This achieves the same effect as Label Smoothing, but $T$ can be adjusted dynamically.

---

### 3.3 When to Increase and Decrease T

Mode collapse detection signal:

$$S(t) = \text{Var}_{z \sim p_z}[D(G(z))]$$

```
Normal training:  each image has different D score  →  S(t) large
Mode collapse:    all images identical → D scores identical  →  S(t) ≈ 0
```

Since $S(t)$ varies in absolute scale depending on the architecture and dataset,
we normalise it by its exponential moving average $\bar{S}(t)$:

$$\bar{S}(t) = \alpha \cdot \bar{S}(t-1) + (1-\alpha) \cdot S(t), \quad \alpha = 0.95$$

$$S_{\text{norm}}(t) = \frac{S(t)}{\bar{S}(t)}$$

$S_{\text{norm}}(t)$ is scale-invariant: a value near 1 means variance is tracking
its recent average (healthy); a value well below 1 indicates a sudden drop
relative to recent history (potential collapse).

Temperature update rule:

$$T(t+1) = \begin{cases}
\min\!\left(T(t) \cdot r_{\text{heat}},\; T_{\max}\right)
  & \text{if } S_{\text{norm}}(t) < \tau \text{ for } k \text{ consecutive steps} \\
\max\!\left(T(t) \cdot r_{\text{cool}},\; T_{\min}\right)
  & \text{otherwise}
\end{cases}$$

Applied only to the generator loss:

```python
# Discriminator update: no T (preserve decision boundary)
loss_D = BCE(D(real), 1) + BCE(D(fake), 0)

# Generator update: apply T
S_t    = Var(D(G(z)))
S_norm = S_t / S_bar          # normalised by EMA
T      = ATS.update(S_norm)
loss_G = BCE(D(G(z)) / T, 1)
```

---

### 3.4 [Post-hoc Discovery] Mathematical Equivalence with Boltzmann Distribution

Writing the distribution induced by logit scaling:

$$p_T(G(z)) \propto \exp\left(\frac{D(G(z))}{T}\right)$$

Compare with the Boltzmann distribution from statistical mechanics:

$$p_T(x) = \frac{1}{Z(T)} \exp\left(-\frac{E(x)}{T}\right)$$

Setting $E(x) = -D(G(z))$ gives exact mathematical equivalence:

$$\exp\left(\frac{D(G(z))}{T}\right) = \exp\left(-\frac{E(x)}{T}\right)$$

| Statistical Mechanics | GAN (ATS) |
|----------------------|-----------|
| Particle state $x$ | Generated image $G(z)$ |
| Energy $E(x)$ | $-D(G(z))$ (negative discriminator score) |
| Low energy preferred | High $D$ score preferred |
| Temperature $T$ | Temperature $T$ |
| Partition function $Z(T)$ | Normalisation constant |

> **Significance:** The `logit / T` idea was motivated pragmatically by Label Smoothing, but when formalised it turned out to be identical in structure to a distribution that has been verified in physics for 150 years. This transforms an empirical heuristic into a theoretically grounded mechanism.

---

## Chapter 4: Thermodynamic Connections (Theoretical Grounding)

### 4.1 Boltzmann Distribution: Controlling Focus vs. Exploration

Physical interpretation of temperature $T$:

$$T \text{ low} \;\Rightarrow\; \text{concentration at low-energy states} \;\Rightarrow\; \text{order (crystal, freezing)}$$
$$T \text{ high} \;\Rightarrow\; \text{uniform exploration of all states} \;\Rightarrow\; \text{disorder (gas)}$$

GAN analogue:

$$T \text{ low} \;\Rightarrow\; \text{generator focuses on high-}D\text{ images} \;\Rightarrow\; \text{mode collapse risk}$$
$$T \text{ high} \;\Rightarrow\; \text{generator explores diverse images} \;\Rightarrow\; \text{diversity maintained}$$

Physical "freezing" corresponds to GAN "mode collapse" — not as metaphor but as shared mathematical structure.

---

### 4.2 Fluctuation-Response Theorem: Why Monitor Variance

**Fluctuation-Response Theorem:**

$$\frac{\partial U}{\partial \beta} = -\text{Var}[E(x)]$$

where $U = \mathbb{E}[E(x)]$ is the internal energy and $\beta = 1/T$ is inverse temperature.

Applied to GAN with $E(x) = -D(G(z))$:

$$\frac{\partial \mathbb{E}[-D(G(z))]}{\partial \beta} = -\text{Var}[D(G(z))]$$

Interpretation:

```
Var ≈ 0:  changing temperature has no effect on the system
          → generator cannot respond to any learning signal
          → frozen = mode collapse

Var > 0:  system responds to temperature changes
          → ATS can effectively modulate training
          → normal learning possible
```

**This provides the theoretical answer to "why variance?"**: Variance quantifies the system's capacity to respond to external intervention (temperature adjustment).

*Note: This relationship holds under the Boltzmann distribution assumption. Whether it holds exactly in practice is subject to empirical verification; we use it here as theoretical motivation.*

---

### 4.3 Free Energy and the Quality-Diversity Trade-off

**Free energy** from thermodynamics:

$$F = U - TS$$

GAN correspondence:

$$F_{\text{GAN}} = \underbrace{-\mathbb{E}[D(G(z))]}_{\text{energy: quality}} - T \cdot \underbrace{H[G(z)]}_{\text{entropy: diversity}}$$

Temperature $T$ directly controls the quality-diversity trade-off:

| Temperature | Effect |
|-------------|--------|
| Low $T$ | Quality-focused; diversity sacrificed |
| High $T$ | Diversity-focused; some quality sacrificed |

ATS dynamically adjusts this trade-off based on observed training state.

---

### 4.4 Difference from Simulated Annealing

| Property | Simulated Annealing | ATS |
|----------|---------------------|-----|
| Temperature schedule | **Monotonically decreasing** | **Non-monotonic** (can increase) |
| Goal | Find single global optimum | Prevent collapse + converge |
| Response | Pre-defined schedule | Real-time reaction to training state |
| Reheating | None | Yes, on collapse detection |

**Key novelty:** SA only lowers temperature; ATS **reheats** when it detects freezing. This non-monotonic schedule is one of ATS's core contributions.

---

### 4.5 Thermodynamic Laws Not Used

The following concepts are not used because they do not have mathematical equivalents in GAN training:

- ❌ **Zeroth law** (thermal equilibrium between systems): no equilibrium concept in GANs
- ❌ **First law** (energy conservation): GAN loss is not conserved
- ❌ **Second law** (entropy increase in closed systems): training is an open system; entropy can decrease
- ❌ **Third law** (zero entropy at absolute zero): $T_{\min} > 0$, so inapplicable

Used:
- ✅ **Boltzmann distribution**: mathematically equivalent to `logit / T`
- ✅ **Fluctuation-Response Theorem**: theoretical motivation for variance monitoring
- ✅ **Free energy minimisation**: quality-diversity trade-off framework

---

## Chapter 5: ATS Mechanism in Detail

### 5.1 Architecture Overview

```
Input: z ~ N(0, I),  dim = 100
       ↓
Generator G (DCGAN):
  ConvTranspose2d(100 → 256, k=4)  +  BatchNorm  +  ReLU
  ConvTranspose2d(256 → 128, k=4, s=2)  +  BatchNorm  +  ReLU
  ConvTranspose2d(128 → 64,  k=4, s=2)  +  BatchNorm  +  ReLU
  ConvTranspose2d(64  → 1,   k=4, s=2, p=3)  +  Tanh
  Output: 28×28 image in [-1, 1]
       ↓
Discriminator D (DCGAN):
  Conv2d(1 → 64,  k=4, s=2, p=3)  +  LeakyReLU(0.2)
  Conv2d(64 → 128, k=4, s=2)  +  BatchNorm  +  LeakyReLU(0.2)
  Conv2d(128 → 256, k=4, s=2)  +  BatchNorm  +  LeakyReLU(0.2)
  Conv2d(256 → 1,  k=4, s=1)
  Output: scalar logit (no sigmoid, raw)
       ↓
ATS Controller:
  S(t)      = Var[D(G(z))]
  S̄(t)      = EMA of S(t)              # exponential moving average
  S_norm(t) = S(t) / S̄(t)             # scale-invariant collapse signal
  Update T based on S_norm(t)
  logit_scaled = logit / T
```

---

### 5.2 ATS Controller Algorithm

State variables: $T$ (current temperature), `low_count`, `steps_since_reheat`, $\bar{S}$ (EMA of $S(t)$)

```
Initialisation:
  S̄ ← None   (set on first step to avoid false reheat)

Each generator training step:

1. S(t) ← Var[D(G(z))]

2. if S̄ is None:
       S̄ ← S(t)
   else:
       S̄ ← α · S̄ + (1 − α) · S(t)      # α = 0.95 (EMA decay)

   S_norm(t) ← S(t) / (S̄ + ε)           # ε = 1e-8 for numerical stability

3. if S_norm(t) < τ:  low_count += 1
   else:              low_count = 0

4. if low_count ≥ k  AND  steps_since_reheat ≥ cooldown:
       T ← min(T × r_heat, T_max)    # reheat
       low_count ← 0
       steps_since_reheat ← 0
   else:
       T ← max(T × r_cool, T_min)    # anneal
       steps_since_reheat += 1

5. logit_scaled ← D(G(z)) / T
   loss_G ← BCEWithLogitsLoss(logit_scaled, 1)
```

Default hyperparameters:

| Parameter | Default | Meaning |
|-----------|---------|---------|
| $\tau$ | **0.8** | Normalised variance threshold: trigger reheat if $S(t)/\bar{S}(t) < \tau$ |
| $k$ | 5 | Consecutive low-variance steps before reheat |
| cooldown | 20 | Minimum steps between reheats |
| $\alpha$ | 0.95 | EMA decay for $\bar{S}(t)$ |
| $T_0$ | 1.0 | Initial temperature |
| $T_{\min}$ | 0.5 | Minimum temperature |
| $T_{\max}$ | 2.0 | Maximum temperature |
| $r_{\text{heat}}$ | **1.3** | Reheat multiplier |
| $r_{\text{cool}}$ | 0.99 | Anneal multiplier |

> **Note on τ:** Unlike fixed absolute thresholds, $\tau = 0.8$ is interpreted as a
> *relative* criterion — "variance dropped to 80 % of its recent average".
> This makes the threshold robust to differences in architecture, dataset, and
> learning rate, requiring no per-experiment calibration.

---

### 5.3 Implementation (Key Parts)

```python
class ATSController:
    def __init__(self, tau=0.8, k=5, cooldown=20,
                 T_init=1.0, T_min=0.5, T_max=2.0,
                 anneal_factor=0.99, reheat_factor=1.3,
                 ema_decay=0.95):
        self.tau = tau
        self.k = k
        self.cooldown = cooldown
        self.T = T_init
        self.T_min = T_min
        self.T_max = T_max
        self.anneal_factor = anneal_factor
        self.reheat_factor = reheat_factor
        self.ema_decay = ema_decay

        self._low_count = 0
        self._steps_since_reheat = cooldown
        self._s_mean = None   # EMA of S(t); None until first step

    def step(self, logits_fake: torch.Tensor) -> tuple:
        """Returns (T, s_raw) — no separate variance computation needed."""
        with torch.no_grad():
            s = float(logits_fake.var().item())

        # Warm-start EMA on first call
        if self._s_mean is None:
            self._s_mean = s if s > 0 else 1.0

        self._s_mean = (self.ema_decay * self._s_mean
                        + (1.0 - self.ema_decay) * s)
        s_norm = s / (self._s_mean + 1e-8)

        if s_norm < self.tau:
            self._low_count += 1
        else:
            self._low_count = 0

        if (self._low_count >= self.k
                and self._steps_since_reheat >= self.cooldown):
            self.T = min(self.T * self.reheat_factor, self.T_max)
            self._low_count = 0
            self._steps_since_reheat = 0
        else:
            self.T = max(self.T * self.anneal_factor, self.T_min)
            self._steps_since_reheat += 1

        return self.T, s   # return raw s for logging

    def scale(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.T


# Training loop
# -- Discriminator update (no T) --
logits_real    = D(real)
logits_fake_D  = D(G(z).detach())
loss_D = BCE(logits_real, real_label) + BCE(logits_fake_D, fake_label)
loss_D.backward(); opt_D.step()

# -- Generator update (apply T) --
logits_fake_G         = D(G(z))
T, s_t                = ats.step(logits_fake_G.detach())  # single variance call
logits_scaled         = ats.scale(logits_fake_G)
loss_G                = BCE(logits_scaled, real_label)
loss_G.backward(); opt_G.step()
```

**Why is T not applied to the discriminator loss?**
The discriminator's role is to distinguish real from fake accurately. Distorting its decision boundary via T would impair discriminator learning. ATS only adjusts the signal seen by the generator, not the discriminator's own objective.

---

## Chapter 6: Experimental Design

### 6.1 Objectives

1. Does ATS improve FID compared to Baseline DCGAN?
2. Does ATS maintain diversity (MPL2) better than Baseline?
3. How do $T(t)$ dynamics relate to training state?
4. How sensitive is performance to $\tau$ and $k$?

### 6.2 Setup

| Factor | Value |
|--------|-------|
| Datasets | MNIST, Fashion-MNIST (28×28 grayscale) |
| Architecture | DCGAN (§5.1) |
| Epochs | 20 |
| Batch size | 128 |
| Learning rate | 2×10⁻⁴ (Adam, β₁=0.5, β₂=0.999) |
| Seeds | 42, 123, 456 |
| Report | Mean ± std over 3 seeds |

### 6.3 Ablation: Baseline vs ATS

```bash
# Baseline
python tgan_ats.py --epochs 20 --seed 42 --no_ats --dataset mnist

# ATS
python tgan_ats.py --epochs 20 --seed 42 --dataset mnist
```

The only difference between conditions is the presence of the ATS controller.

### 6.4 Evaluation Metrics

**FID (Fréchet Inception Distance)** ↓

$$\text{FID} = \|\mu_r - \mu_g\|^2 + \text{tr}\left(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\right)$$

Computed between 10,000 real images and 10,000 generated images using InceptionV3 features.

**Mean Pairwise L2 Distance (MPL2)** ↑

$$\text{MPL2} = \frac{1}{\binom{N}{2}} \sum_{i<j} \|G(z_i) - G(z_j)\|_2$$

High MPL2 indicates diverse generation; low MPL2 indicates mode collapse.

### 6.5 Hyperparameter Sensitivity

Grid search over $\tau$ and $k$. Since $\tau$ is now a *normalised* threshold
($S_{\text{norm}} = S(t)/\bar{S}(t)$), the meaningful search range is between
0 and 1, centred around values that separate "healthy" from "collapsing" states:

| Parameter | Values |
|-----------|--------|
| $\tau$ | 0.5, 0.7, 0.8, 0.9, 0.95 |
| $k$ | 3, 5, 10 |

15 configurations × 3 seeds = 45 runs. FID measured for each.

> **Rationale for range:** $S_{\text{norm}} \approx 1$ during stable training. A
> value of 0.5 means variance halved relative to its recent average — a strong
> collapse signal. A value of 0.95 is more sensitive, triggering reheat on any
> sustained dip below 95 % of the moving average.

### 6.6 Temperature Dynamics Visualisation

```bash
python plot_beta.py \
    --log_path runs_ats/training_log.json \
    --compare runs_baseline/training_log.json
```

Produces:
- $T(t)$ and $\beta(t) = 1/T(t)$ curves over training
- $S(t)$ (raw variance) over training
- ATS vs Baseline loss comparison
- Reheat event annotations (visible as upward jumps in $T(t)$)

### 6.7 Results (Pending)

| Condition | FID ↓ | MPL2 ↑ | Reheats |
|-----------|-------|--------|---------|
| Baseline MNIST (seed=42) | [TBD] | [TBD] | — |
| ATS MNIST (seed=42) | [TBD] | [TBD] | [TBD] |
| Baseline MNIST (seed=123) | [TBD] | [TBD] | — |
| ATS MNIST (seed=123) | [TBD] | [TBD] | [TBD] |
| Baseline MNIST (seed=456) | [TBD] | [TBD] | — |
| ATS MNIST (seed=456) | [TBD] | [TBD] | [TBD] |
| **MNIST mean ± std** | **[TBD]** | **[TBD]** | **[TBD]** |
| Baseline Fashion-MNIST (3 seeds) | [TBD] | [TBD] | — |
| ATS Fashion-MNIST (3 seeds) | [TBD] | [TBD] | [TBD] |
| **Fashion-MNIST mean ± std** | **[TBD]** | **[TBD]** | **[TBD]** |

---

## Chapter 7: Will This Actually Help? — An Honest Analysis

### 7.1 Reasons It Might Work

**1. Theoretical consistency**

The mathematical equivalence with the Boltzmann distribution is not metaphor. Temperature controlling the focus-vs-exploration trade-off is 150 years of validated physics. The same mathematical structure operating in GANs should produce analogous effects.

**2. Label Smoothing already works**

Salimans et al. (2016) validated that fixed softening (0.9) improves GAN training. ATS is the adaptive version of this, which should improve on fixed softening by responding to actual training state rather than applying uniformly.

**3. Adaptive vs static: general principle**

Dynamic hyperparameter adaptation (learning rate scheduling, momentum adaptation) consistently outperforms static settings in deep learning. ATS applies this principle to temperature.

**4. Fluctuation-Response Theorem support**

Increasing $T$ when variance is near zero is theoretically motivated: this is the condition under which temperature changes have the largest effect on system state, creating conditions for the generator to escape the collapsed attractor.

**5. Orthogonality to existing methods**

ATS does not conflict with WGAN-GP, Spectral Normalization, or Label Smoothing. It addresses a different dimension (dynamic output scaling) that these methods leave untouched.

---

### 7.2 Reasons It Might Not Work (Limitations)

**1. τ is empirically set, not theoretically derived** *(partially mitigated)*

The appropriate variance threshold depends on the model architecture, dataset, and learning rate. The normalised formulation ($\tau$ on $S_{\text{norm}} = S/\bar{S}$) removes the dependence on absolute variance scale, making $\tau = 0.8$ a meaningful relative criterion across different settings. However, the exact boundary between "collapsing" and "converging" relative variance remains empirically determined and may require tuning for significantly different architectures.

**2. Low variance ≠ mode collapse** *(partially mitigated)*

Variance decreases not only during mode collapse but also during healthy convergence. The EMA normalisation partially addresses this: during healthy convergence, both $S(t)$ and $\bar{S}(t)$ decrease together, keeping $S_{\text{norm}} \approx 1$. A genuine collapse produces a *sudden* drop, making $S_{\text{norm}} \ll 1$. However, a slow, gradual collapse may still be misclassified as healthy convergence.

**3. MNIST is too easy**

Baseline DCGAN already produces reasonable results on MNIST. Any improvement from ATS may be too small to be statistically significant over 3 seeds. Fashion-MNIST is harder and may show clearer differences, but this is not guaranteed.

**4. Single scalar summarises high-dimensional state**

$S(t) = \text{Var}[D(G(z))]$ collapses the entire training state into one number. A generator covering 2 out of 10 modes can still produce high variance (between the 2 modes) while being in a partial mode collapse. The metric may miss partial collapses.

**5. Independence assumption**

The analysis of reheat trigger probability assumes k consecutive low-variance steps are independent, but consecutive mini-batch statistics share autocorrelation within an epoch. This is a limitation of the theoretical framing rather than the mechanism itself.

---

### 7.3 Realistic Expectations

| Scenario | MNIST FID | Fashion-MNIST FID | Notes |
|----------|-----------|-------------------|-------|
| Optimistic | −10 to −15% | −15 to −20% | Clear reheating events visible in $T(t)$ |
| Realistic | −1 to −5% | −5 to −10% | Modest but consistent improvement |
| Pessimistic | No significant difference | No significant difference | But $T(t)$ dynamics are still informative |

All scenarios have value: even a null result provides evidence about the conditions under which dynamic temperature scaling is effective, and the $T(t)$ dynamics analysis contributes to understanding GAN training.

---

## Reproducibility

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train ATS (MNIST, seed=42)
python tgan_ats.py --epochs 20 --seed 42

# 3. Train Baseline
python tgan_ats.py --epochs 20 --seed 42 --no_ats --out_dir runs_baseline

# 4. Evaluate FID
python eval_fid.py --gen_dir runs_ats/fid_samples --limit 10000

# 5. Visualise temperature dynamics
python plot_beta.py \
    --log_path runs_ats/training_log.json \
    --compare runs_baseline/training_log.json

# 6. Diversity proxy
python metrics_simple.py --gen_dir runs_ats/fid_samples

# 7. Full experiment suite (3 seeds × 2 datasets × 2 modes + sensitivity)
python run_experiments.py --epochs 20
```

---

## References

1. Goodfellow, I. et al. (2014). Generative adversarial nets. *NeurIPS*, 27.
2. Arjovsky, M., Chintala, S., & Bottou, L. (2017). Wasserstein GAN. *ICML*, 70, 214–223.
3. Gulrajani, I. et al. (2017). Improved training of Wasserstein GANs. *NeurIPS*, 30.
4. Miyato, T. et al. (2018). Spectral normalization for generative adversarial networks. *ICLR*.
5. Salimans, T. et al. (2016). Improved techniques for training GANs. *NeurIPS*, 29.
6. Mescheder, L., Geiger, A., & Nowozin, S. (2018). Which training methods for GANs do actually converge? *ICML*, 80, 3481–3490.
7. Lin, Z. et al. (2018). PacGAN: The power of two samples in generative adversarial networks. *NeurIPS*, 31.
8. Xiao, Z., Kreis, K., & Vahdat, A. (2022). Tackling the generative learning trilemma with denoising diffusion GANs. *ICLR*.
9. Wang, Z., Zheng, H., He, P., Chen, W., & Zhou, M. (2022). Diffusion-GAN: Training GANs with diffusion. In *International Conference on Learning Representations (ICLR)*, 2023. arXiv:2206.02262.
10. Luo, Y., & Yang, Z. (2024). DynGAN: Solving mode collapse in GANs with dynamic clustering. *IEEE TPAMI*. DOI: 10.1109/TPAMI.2024.3367532.
11. Radford, A., Metz, L., & Chintala, S. (2015). Unsupervised representation learning with deep convolutional generative adversarial networks. *arXiv*:1511.06434.

---

*Experimental results will be added upon completion of training runs.*
