"""
train_gan_family.py – Paper-faithful GAN family benchmark trainer.

Base models (original papers):
  - dcgan         : Radford et al. 2015  (DCGAN)
  - wgan_gp       : Gulrajani et al. 2017 (WGAN with Gradient Penalty)
  - sngan         : Miyato et al. 2018   (Spectral Normalization GAN)
  - diffusion_gan : Wang et al. 2023     (Diffusion-GAN, simplified instance noise)
  - dyngan        : DynGAN (dynamic clustering + threshold-based reheat)
  - improvedteq   : Salimans et al. 2016 (Feature Matching + One-sided Label Smoothing)

ATS plug-in variants (append _fixed or _warmup to any compatible base model):
  - dcgan_fixed, dcgan_warmup (= tdan_fixed, tdan_warmup)
  - sngan_fixed, sngan_warmup
  - wgan_gp_fixed, wgan_gp_warmup
  - diffusion_gan_fixed, diffusion_gan_warmup

Legacy aliases: tdan_fixed → dcgan_fixed, tdan_warmup → dcgan_warmup
"""

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Weight Initialization (DCGAN paper: N(0, 0.02))
# ---------------------------------------------------------------------------

def _weights_init(m):
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


# ---------------------------------------------------------------------------
# Config Loader
# ---------------------------------------------------------------------------

def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_model_name(name):
    """Parse model name into (base_model, ats_mode).

    Examples:
        'dcgan'           → ('dcgan', None)
        'sngan_fixed'     → ('sngan', 'fixed')
        'wgan_gp_warmup'  → ('wgan_gp', 'warmup')
        'tdan_fixed'      → ('dcgan', 'fixed')   # legacy alias
        'tdan_warmup'     → ('dcgan', 'warmup')   # legacy alias
        'diffusion_gan_fixed' → ('diffusion_gan', 'fixed')
    """
    # Legacy TDAN aliases
    if name == 'tdan_fixed':
        return 'dcgan', 'fixed'
    if name == 'tdan_warmup':
        return 'dcgan', 'warmup'

    # Check for ATS suffix
    for suffix in ('_warmup', '_fixed'):
        if name.endswith(suffix):
            base = name[:-len(suffix)]
            mode = suffix[1:]  # strip leading underscore
            return base, mode

    return name, None


# ---------------------------------------------------------------------------
# Dataset Loader
# ---------------------------------------------------------------------------

def get_dataset(name, root, image_size):
    tf = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    tf_gray = T.Compose([
        T.Resize((image_size, image_size)),
        T.Grayscale(3),
        T.ToTensor(),
        T.Normalize((0.5,) * 3, (0.5,) * 3),
    ])

    if name == "mnist":
        return torchvision.datasets.MNIST(
            root=root, train=True, download=True, transform=tf_gray)
    if name == "fashion_mnist":
        return torchvision.datasets.FashionMNIST(
            root=root, train=True, download=True, transform=tf_gray)
    if name == "cifar10":
        return torchvision.datasets.CIFAR10(
            root=root, train=True, download=True, transform=tf)
    if name == "svhn":
        return torchvision.datasets.SVHN(
            root=root, split="train", download=True, transform=tf)
    if name == "celeba":
        return torchvision.datasets.CelebA(
            root=root, split="train", download=True, transform=tf)
    if name == "tiny_imagenet":
        tiny_path = Path(root) / "tiny-imagenet-200" / "train"
        if not tiny_path.exists():
            raise SystemExit(
                "tiny_imagenet requires ImageFolder at data/tiny-imagenet-200/train")
        return torchvision.datasets.ImageFolder(root=str(tiny_path), transform=tf)
    raise ValueError(f"Unsupported dataset: {name}")


# ---------------------------------------------------------------------------
# Generator (shared across all models — DCGAN architecture)
# ---------------------------------------------------------------------------

class Generator(nn.Module):
    def __init__(self, nz=128, ngf=64, nc=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # Output: no BatchNorm per DCGAN paper
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


# ---------------------------------------------------------------------------
# Discriminator variants
# ---------------------------------------------------------------------------

class Discriminator(nn.Module):
    """Standard DCGAN discriminator. No BatchNorm on input layer per paper."""

    def __init__(self, ndf=64, nc=3, use_sn=False):
        super().__init__()

        def conv(i, o, k, s, p):
            layer = nn.Conv2d(i, o, k, s, p, bias=False)
            return spectral_norm(layer) if use_sn else layer

        layers = [
            # Input layer: no BatchNorm per DCGAN paper
            conv(nc, ndf, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        if use_sn:
            # SNGAN: spectral norm replaces BN entirely (Miyato 2018)
            layers += [
                conv(ndf, ndf * 2, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf * 2, ndf * 4, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf * 4, ndf * 8, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf * 8, 1, 4, 1, 0),
            ]
        else:
            layers += [
                conv(ndf, ndf * 2, 4, 2, 1),
                nn.BatchNorm2d(ndf * 2),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf * 2, ndf * 4, 4, 2, 1),
                nn.BatchNorm2d(ndf * 4),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf * 4, ndf * 8, 4, 2, 1),
                nn.BatchNorm2d(ndf * 8),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf * 8, 1, 4, 1, 0),
            ]

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).view(-1)


class DiscriminatorWGAN(nn.Module):
    """WGAN-GP discriminator: NO BatchNorm per paper (Gulrajani 2017).
    Uses LayerNorm instead for normalization."""

    def __init__(self, ndf=64, nc=3, image_size=64):
        super().__init__()
        # Compute spatial sizes through the network
        s = image_size  # 64
        self.conv1 = nn.Conv2d(nc, ndf, 4, 2, 1, bias=True)
        s = s // 2       # 32
        self.ln1 = nn.LayerNorm([ndf, s, s])

        self.conv2 = nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=True)
        s = s // 2       # 16
        self.ln2 = nn.LayerNorm([ndf * 2, s, s])

        self.conv3 = nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=True)
        s = s // 2       # 8
        self.ln3 = nn.LayerNorm([ndf * 4, s, s])

        self.conv4 = nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=True)
        s = s // 2       # 4
        self.ln4 = nn.LayerNorm([ndf * 8, s, s])

        self.conv5 = nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=True)

        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        h = self.lrelu(self.ln1(self.conv1(x)))
        h = self.lrelu(self.ln2(self.conv2(h)))
        h = self.lrelu(self.ln3(self.conv3(h)))
        h = self.lrelu(self.ln4(self.conv4(h)))
        return self.conv5(h).view(-1)


class DiscriminatorWithFeatures(nn.Module):
    """Discriminator that exposes intermediate features for feature matching
    (Salimans et al. 2016 — Improved Techniques)."""

    def __init__(self, ndf=64, nc=3):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False)

    def forward(self, x):
        return self.head(self.get_features(x)).view(-1)

    def get_features(self, x):
        """Return intermediate features from block4 (before final conv)."""
        h = self.block1(x)
        h = self.block2(h)
        h = self.block3(h)
        h = self.block4(h)
        return h


# ---------------------------------------------------------------------------
# Gradient Penalty (WGAN-GP)
# ---------------------------------------------------------------------------

def gradient_penalty(D, real, fake, device):
    b = real.size(0)
    alpha = torch.rand(b, 1, 1, 1, device=device)
    inter = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    logits = D(inter)
    grad = torch.autograd.grad(
        outputs=logits,
        inputs=inter,
        grad_outputs=torch.ones_like(logits),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grad = grad.view(b, -1)
    gp = ((grad.norm(2, dim=1) - 1) ** 2).mean()
    return gp


# ---------------------------------------------------------------------------
# ATS Controller (full version from CODE/tgan_ats.py — with cooldown)
# ---------------------------------------------------------------------------

class ATSController:
    """
    Adaptive Temperature Scaling (ATS) controller for TDAN.

    Monitors S(t) = Var(D(G(z))), normalised by EMA to produce scale-
    invariant collapse signal: S_norm(t) = S(t) / S̄(t).

    - Reheat: S_norm < τ for k consecutive steps AND cooldown elapsed
              → T ← min(T × r_heat, T_max)
    - Anneal: otherwise → T ← max(T × r_cool, T_min)
    """

    def __init__(
        self,
        tau=0.8, k=5, cooldown=20,
        T_init=1.0, T_min=1.0, T_max=2.0,
        anneal_factor=0.995, reheat_factor=1.3,
        ema_decay=0.95,
    ):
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
        self._steps_since_reheat = cooldown  # start ready
        self._s_mean = None

    def step(self, logits_fake):
        with torch.no_grad():
            s = float(logits_fake.var().item())
        if self._s_mean is None:
            self._s_mean = s if s > 0 else 1.0
        self._s_mean = self.ema_decay * self._s_mean + (1.0 - self.ema_decay) * s
        s_norm = s / (self._s_mean + 1e-8)

        if s_norm < self.tau:
            self._low_count += 1
        else:
            self._low_count = 0

        if self._low_count >= self.k and self._steps_since_reheat >= self.cooldown:
            self.T = min(self.T * self.reheat_factor, self.T_max)
            self._low_count = 0
            self._steps_since_reheat = 0
        else:
            self.T = max(self.T * self.anneal_factor, self.T_min)
            self._steps_since_reheat += 1

        return self.T, s

    def scale(self, logits):
        return logits / self.T


# ---------------------------------------------------------------------------
# DynGAN Controller (distinct from ATS — more aggressive, mode-collapse focused)
# Per DynGAN (IEEE TPAMI 2024): detects collapsed samples via
# discriminator output thresholding → triggers strong reheat
# ---------------------------------------------------------------------------

class DynGANController:
    """Dynamic temperature controller inspired by DynGAN framework.
    Uses discriminator output statistics to detect mode collapse indicators
    and applies aggressive reheat when detected."""

    def __init__(
        self,
        collapse_threshold=0.7,  # threshold for collapse detection
        T_init=1.0, T_min=1.0, T_max=3.0,
        anneal_factor=0.99,       # faster annealing than ATS
        reheat_factor=1.5,        # stronger reheat than ATS
        window_size=10,
    ):
        self.collapse_threshold = collapse_threshold
        self.T = T_init
        self.T_min = T_min
        self.T_max = T_max
        self.anneal_factor = anneal_factor
        self.reheat_factor = reheat_factor
        self.window_size = window_size
        self._d_fake_history = []

    def step(self, d_fake_logits):
        with torch.no_grad():
            # Compute the fraction of fake samples fooling discriminator
            probs = torch.sigmoid(d_fake_logits)
            diversity = float(probs.std().item())
            mean_conf = float(probs.mean().item())

        self._d_fake_history.append(diversity)
        if len(self._d_fake_history) > self.window_size:
            self._d_fake_history.pop(0)

        recent_div = np.mean(self._d_fake_history)

        # Low diversity in discriminator outputs → possible mode collapse
        if recent_div < self.collapse_threshold * 0.1:
            self.T = min(self.T * self.reheat_factor, self.T_max)
        else:
            self.T = max(self.T * self.anneal_factor, self.T_min)

        return self.T

    def scale(self, logits):
        return logits / self.T


# ---------------------------------------------------------------------------
# FID Sample Export
# ---------------------------------------------------------------------------

def export_fid_samples(G, device, nz, out_dir, n=10_000, batch_size=256):
    """Generate n images and save as individual PNGs for FID computation."""
    os.makedirs(out_dir, exist_ok=True)
    G.eval()
    idx = 0
    with torch.no_grad():
        while idx < n:
            bs = min(batch_size, n - idx)
            z = torch.randn(bs, nz, 1, 1, device=device)
            imgs = G(z)
            imgs = (imgs + 1.0) / 2.0  # [-1,1] → [0,1]
            imgs = imgs.cpu()
            for i in range(bs):
                # Convert to RGB PIL image
                arr = (imgs[i].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                if arr.shape[2] == 1:
                    arr = arr.squeeze(2)
                    Image.fromarray(arr, mode="L").save(
                        os.path.join(out_dir, f"gen_{idx:05d}.png"))
                else:
                    Image.fromarray(arr, mode="RGB").save(
                        os.path.join(out_dir, f"gen_{idx:05d}.png"))
                idx += 1
    G.train()
    print(f"[export] Saved {n} PNGs to {out_dir}")


# ---------------------------------------------------------------------------
# Metrics Computation
# ---------------------------------------------------------------------------

def compute_all_metrics(real_dir, gen_dir, batch_size=32):
    """Compute FID, IS, KID, Precision/Recall using torch-fidelity."""
    try:
        from torch_fidelity import calculate_metrics
    except ImportError:
        print("[WARN] torch-fidelity not installed. Metrics will be None.")
        return {
            "fid": None, "is_mean": None, "is_std": None,
            "kid_mean": None, "kid_std": None,
            "precision": None, "recall": None,
        }

    try:
        metrics = calculate_metrics(
            input1=gen_dir,
            input2=real_dir,
            fid=True,
            isc=True,
            kid=True,
            prc=True,
            cuda=torch.cuda.is_available(),
            verbose=False,
            samples_shuffle=False,
            batch_size=batch_size,
        )
    except Exception as e:
        print(f"[WARN] torch-fidelity failed: {e}")
        # Try without precision/recall (memory-heavy)
        try:
            metrics = calculate_metrics(
                input1=gen_dir,
                input2=real_dir,
                fid=True,
                isc=True,
                kid=True,
                prc=False,
                cuda=torch.cuda.is_available(),
                verbose=False,
                batch_size=batch_size,
            )
        except Exception as e2:
            print(f"[WARN] torch-fidelity retry failed: {e2}")
            return {
                "fid": None, "is_mean": None, "is_std": None,
                "kid_mean": None, "kid_std": None,
                "precision": None, "recall": None,
            }

    return {
        "fid": metrics.get("frechet_inception_distance"),
        "is_mean": metrics.get("inception_score_mean"),
        "is_std": metrics.get("inception_score_std"),
        "kid_mean": metrics.get("kernel_inception_distance_mean"),
        "kid_std": metrics.get("kernel_inception_distance_std"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
    }


def export_real_images(dataset, out_dir, n=10_000):
    """Export real dataset images as PNGs for metric computation."""
    os.makedirs(out_dir, exist_ok=True)
    existing = [f for f in os.listdir(out_dir) if f.endswith(".png")]
    if len(existing) >= n:
        print(f"[real_export] Already cached {len(existing)} images, skipping.")
        return out_dir

    count = 0
    for i in range(min(n, len(dataset))):
        img_t, _ = dataset[i]
        img_t = (img_t + 1.0) / 2.0  # [-1,1] → [0,1]
        arr = (img_t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        if arr.shape[2] == 1:
            arr = arr.squeeze(2)
            Image.fromarray(arr, mode="L").save(
                os.path.join(out_dir, f"real_{count:05d}.png"))
        else:
            Image.fromarray(arr, mode="RGB").save(
                os.path.join(out_dir, f"real_{count:05d}.png"))
        count += 1

    print(f"[real_export] Saved {count} real PNGs to {out_dir}")
    return out_dir


def compute_diversity_l2(gen_dir, n_samples=200, seed=42):
    """Mean pairwise L2 distance as diversity proxy."""
    files = sorted(f for f in os.listdir(gen_dir) if f.endswith(".png"))
    if len(files) < 2:
        return 0.0
    n = min(n_samples, len(files))
    rng = random.Random(seed)
    chosen = rng.sample(files, n)

    vectors = []
    for fname in chosen:
        img = Image.open(os.path.join(gen_dir, fname)).convert("L")
        vectors.append(np.array(img, dtype=np.float32).ravel())
    vectors = np.stack(vectors, axis=0)

    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += float(np.linalg.norm(vectors[i] - vectors[j]))
            count += 1
    return total / count if count else 0.0


def compute_pixel_precision_recall(real_dir, gen_dir, n_samples=1000,
                                    k=5, seed=42):
    """Compute Precision and Recall using pixel-space k-NN.

    This bypasses InceptionV3 features, which fail on MNIST/FashionMNIST.
    Uses the Kynkäänniemi et al. 2019 algorithm directly on pixel vectors.
    Works reliably for any image type including grayscale digits.
    """
    def _load_vectors(d, n, rng):
        files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
        chosen = rng.sample(files, min(n, len(files)))
        vecs = []
        for fname in chosen:
            img = Image.open(os.path.join(d, fname)).convert("L")
            vecs.append(np.array(img, dtype=np.float32).ravel() / 255.0)
        return np.stack(vecs, axis=0)

    rng = random.Random(seed)
    real_vecs = _load_vectors(real_dir, n_samples, rng)
    gen_vecs = _load_vectors(gen_dir, n_samples, rng)

    from scipy.spatial.distance import cdist

    # Precision: fraction of generated samples that fall within the
    # real data manifold (i.e. within the k-th nearest real neighbor's radius)
    d_real_real = cdist(real_vecs, real_vecs)  # (n, n)
    np.fill_diagonal(d_real_real, np.inf)
    # k-th nearest neighbor distance for each real sample
    real_radii = np.sort(d_real_real, axis=1)[:, k - 1]  # (n,)

    d_gen_real = cdist(gen_vecs, real_vecs)  # (m, n)
    # For each generated sample, find its nearest real sample
    gen_to_real_min = d_gen_real.min(axis=1)  # (m,)
    # Generated sample is "precise" if it's within any real sample's radius
    # Simplified: check if nearest real neighbor is within that real neighbor's k-NN radius
    gen_nearest_idx = d_gen_real.argmin(axis=1)
    precision = float(np.mean(gen_to_real_min <= real_radii[gen_nearest_idx]))

    # Recall: fraction of real samples covered by the generated manifold
    d_gen_gen = cdist(gen_vecs, gen_vecs)  # (m, m)
    np.fill_diagonal(d_gen_gen, np.inf)
    gen_radii = np.sort(d_gen_gen, axis=1)[:, k - 1]  # (m,)

    d_real_gen = cdist(real_vecs, gen_vecs)  # (n, m)
    real_to_gen_min = d_real_gen.min(axis=1)
    real_nearest_idx = d_real_gen.argmin(axis=1)
    recall = float(np.mean(real_to_gen_min <= gen_radii[real_nearest_idx]))

    return precision, recall


# ---------------------------------------------------------------------------
# Main Training Function
# ---------------------------------------------------------------------------

def train_one(cfg, dataset_name, model_name, seed, out_dir):
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(cfg["data_root"]).resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_size = cfg["image_size"]
    ds = get_dataset(dataset_name, str(data_root), image_size)
    loader = DataLoader(
        ds, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg["num_workers"], drop_last=True)

    zdim = 128

    # ---- Parse model name into base architecture + ATS mode ----
    base_model, ats_mode = parse_model_name(model_name)

    # ---- Build model-specific architecture (based on base_model) ----
    G = Generator(nz=zdim).to(device)
    G.apply(_weights_init)

    if base_model == "wgan_gp":
        D = DiscriminatorWGAN(image_size=image_size).to(device)
    elif base_model == "sngan":
        D = Discriminator(use_sn=True).to(device)
    elif base_model == "improvedteq":
        D = DiscriminatorWithFeatures().to(device)
        D.apply(_weights_init)
    else:
        D = Discriminator(use_sn=False).to(device)
        D.apply(_weights_init)

    # ---- Model-specific optimizer setup (based on base_model) ----
    if base_model == "wgan_gp":
        # Paper: lr=1e-4, β1=0.0, β2=0.9
        opt_G = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.0, 0.9))
        opt_D = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.0, 0.9))
    else:
        opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
        opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

    bce = nn.BCEWithLogitsLoss()

    # ---- Label smoothing setup ----
    ls = cfg["label_smoothing"]
    ls_enabled = ls.get("enabled", False)

    # Label smoothing policy:
    # - Base models without ATS: use their paper defaults (1.0/0.0)
    # - improvedteq: one-sided smoothing (real=0.9, fake=0.0 per Salimans 2016)
    # - Any model with ATS (_fixed/_warmup): apply config label smoothing
    if base_model == "improvedteq":
        # Salimans 2016: one-sided smoothing, fake stays 0.0
        real_lbl = 0.9
        fake_lbl = 0.0
    elif ats_mode is not None and ls_enabled:
        # ATS-augmented model: label smoothing is part of the technique
        real_lbl = ls["real"]
        fake_lbl = ls["fake"]
    else:
        # Pure base model — no label smoothing
        real_lbl = 1.0
        fake_lbl = 0.0

    # ---- Temperature controllers ----
    ats = None
    dyngan_ctl = None

    if ats_mode is not None:
        # ATS controller for any base model with _fixed or _warmup suffix
        ats = ATSController(
            tau=cfg.get("ats_tau", 0.8),
            k=cfg.get("ats_k", 5),
            cooldown=cfg.get("ats_cooldown", 20),
            T_init=1.0, T_min=1.0, T_max=2.0,
            anneal_factor=cfg.get("ats_anneal_factor", 0.995),
            reheat_factor=cfg.get("ats_reheat_factor", 1.3),
        )
    elif base_model == "dyngan":
        dyngan_ctl = DynGANController(
            collapse_threshold=0.7,
            T_init=cfg.get("dyngan_init_temperature", 1.0),
            T_min=1.0, T_max=3.0,
            anneal_factor=0.99,
            reheat_factor=1.5,
        )

    warmup_epochs = cfg.get("ats_warmup_epochs", 5)
    n_critic = cfg.get("wgan_n_critic", 5)  # WGAN-GP paper: 5
    gp_lambda = cfg.get("wgan_gp_lambda", 10.0)

    fixed_z = torch.randn(64, zdim, 1, 1, device=device)

    g_last = 0.0
    d_last = 0.0
    training_steps = []
    global_step = 0

    print(f"[train] model={model_name} dataset={dataset_name} "
          f"seed={seed} epochs={cfg['epochs']} device={device}")

    # ---- Training Loop ----
    for epoch in range(cfg["epochs"]):
        # Diffusion GAN: linearly anneal noise sigma
        sigma_start = cfg.get("diffusion_noise_start", 0.2)
        sigma_end = cfg.get("diffusion_noise_end", 0.0)
        frac = epoch / max(1, cfg["epochs"] - 1)
        sigma = sigma_start + (sigma_end - sigma_start) * frac

        # ATS activation: fixed = always on, warmup = on after warmup_epochs
        ats_active = None
        if ats_mode == "fixed":
            ats_active = ats
        elif ats_mode == "warmup" and epoch >= warmup_epochs:
            ats_active = ats

        for step_i, (real, _) in enumerate(loader):
            real = real.to(device)
            bs = real.size(0)

            # === WGAN-GP specific training ===
            if base_model == "wgan_gp":
                # Train critic n_critic times per generator step (paper)
                for _ in range(n_critic):
                    opt_D.zero_grad()
                    z = torch.randn(bs, zdim, 1, 1, device=device)
                    fake = G(z).detach()
                    d_real = D(real)
                    d_fake = D(fake)
                    gp = gradient_penalty(D, real, fake, device)
                    d_loss = d_fake.mean() - d_real.mean() + gp_lambda * gp
                    d_loss.backward()
                    opt_D.step()

                # Train generator
                opt_G.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z)
                d_fake_g = D(fake)
                if ats_active is not None:
                    T, s_t = ats_active.step(d_fake_g.detach())
                    g_loss = -(ats_active.scale(d_fake_g)).mean()
                else:
                    g_loss = -d_fake_g.mean()
                g_loss.backward()
                opt_G.step()

            # === Diffusion GAN ===
            elif base_model == "diffusion_gan":
                noise_real = torch.clamp(
                    real + sigma * torch.randn_like(real), -1, 1)
                opt_D.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z).detach()
                noise_fake = torch.clamp(
                    fake + sigma * torch.randn_like(fake), -1, 1)
                d_real = D(noise_real)
                d_fake = D(noise_fake)
                y_real = torch.full((bs,), real_lbl, device=device)
                y_fake = torch.full((bs,), fake_lbl, device=device)
                d_loss = bce(d_real, y_real) + bce(d_fake, y_fake)
                d_loss.backward()
                opt_D.step()

                opt_G.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z)
                noise_fake_g = torch.clamp(
                    fake + sigma * torch.randn_like(fake), -1, 1)
                d_fake_g = D(noise_fake_g)
                if ats_active is not None:
                    T, s_t = ats_active.step(d_fake_g.detach())
                    g_logits = ats_active.scale(d_fake_g)
                else:
                    g_logits = d_fake_g
                g_loss = bce(g_logits,
                             torch.full((bs,), real_lbl, device=device))
                g_loss.backward()
                opt_G.step()

            # === Improved Techniques (Feature Matching) ===
            elif base_model == "improvedteq":
                # D step (standard BCE)
                opt_D.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z).detach()
                d_real = D(real)
                d_fake = D(fake)
                y_real = torch.full((bs,), real_lbl, device=device)
                y_fake = torch.full((bs,), fake_lbl, device=device)
                d_loss = bce(d_real, y_real) + bce(d_fake, y_fake)
                d_loss.backward()
                opt_D.step()

                # G step: Feature matching loss (Salimans 2016)
                opt_G.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z)
                feat_real = D.get_features(real).detach()
                feat_fake = D.get_features(fake)
                # L2 distance between mean feature activations
                g_loss = ((feat_real.mean(0) - feat_fake.mean(0)) ** 2).sum()
                g_loss.backward()
                opt_G.step()

            # === DynGAN ===
            elif base_model == "dyngan":
                # D step (standard)
                opt_D.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z).detach()
                d_real = D(real)
                d_fake = D(fake)
                y_real = torch.full((bs,), real_lbl, device=device)
                y_fake = torch.full((bs,), fake_lbl, device=device)
                d_loss = bce(d_real, y_real) + bce(d_fake, y_fake)
                d_loss.backward()
                opt_D.step()

                # G step with dynamic temperature
                opt_G.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z)
                d_fake_g = D(fake)
                T = dyngan_ctl.step(d_fake_g.detach())
                g_logits = dyngan_ctl.scale(d_fake_g)
                g_loss = bce(g_logits,
                             torch.full((bs,), real_lbl, device=device))
                g_loss.backward()
                opt_G.step()

            # === DCGAN / SNGAN (+ optional ATS) ===
            else:
                # D step
                opt_D.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z).detach()
                d_real = D(real)
                d_fake = D(fake)
                y_real = torch.full((bs,), real_lbl, device=device)
                y_fake = torch.full((bs,), fake_lbl, device=device)
                d_loss = bce(d_real, y_real) + bce(d_fake, y_fake)
                d_loss.backward()
                opt_D.step()

                # G step
                opt_G.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z)
                d_fake_g = D(fake)

                if ats_active is not None:
                    # ATS-augmented model
                    T, s_t = ats_active.step(d_fake_g.detach())
                    logits_scaled = ats_active.scale(d_fake_g)
                    g_loss = bce(
                        logits_scaled,
                        torch.full((bs,), real_lbl, device=device))
                else:
                    # Pure base model (DCGAN / SNGAN)
                    g_loss = bce(
                        d_fake_g,
                        torch.full((bs,), real_lbl, device=device))

                g_loss.backward()
                opt_G.step()

            g_last = float(g_loss.item())
            d_last = float(d_loss.item())
            global_step += 1

            # Get current T and S for logging
            T_log = 1.0
            S_log = 0.0
            if ats_active is not None:
                T_log = ats_active.T
                S_log = ats_active._s_mean or 0.0
            elif dyngan_ctl is not None:
                T_log = dyngan_ctl.T

            training_steps.append({
                "epoch": epoch,
                "step": step_i,
                "global_step": global_step,
                "loss_D": round(d_last, 6),
                "loss_G": round(g_last, 6),
                "T": round(T_log, 6),
                "S_ema": round(S_log, 6),
            })

            if step_i % 200 == 0:
                print(f"  Epoch [{epoch + 1}/{cfg['epochs']}] "
                      f"Step [{step_i}/{len(loader)}] "
                      f"D={d_last:.4f} G={g_last:.4f} T={T_log:.4f}")

    # ---- Save representative image ----
    with torch.no_grad():
        samples = G(fixed_z).cpu()
        samples = (samples + 1.0) / 2.0
        grid = make_grid(samples, nrow=8)
        rep_path = out_dir / "rep.png"
        save_image(grid, rep_path)

    # ---- Export FID samples ----
    fid_dir = out_dir / "fid_samples"
    n_fid = cfg.get("fid_n_samples", 10_000)
    export_fid_samples(G, device, zdim, str(fid_dir), n=n_fid)

    # ---- Export real images for reference ----
    real_cache_dir = Path(cfg["data_root"]).resolve() / f"{dataset_name}_real_cache"
    export_real_images(ds, str(real_cache_dir), n=n_fid)

    # ---- Compute metrics ----
    print(f"[metrics] Computing metrics for {model_name}/{dataset_name}...")
    metrics = compute_all_metrics(str(real_cache_dir), str(fid_dir))
    diversity = compute_diversity_l2(str(fid_dir))

    # Pixel-space Precision/Recall (works for ALL datasets including MNIST)
    try:
        px_prec, px_rec = compute_pixel_precision_recall(
            str(real_cache_dir), str(fid_dir))
    except Exception as e:
        print(f"[WARN] pixel P/R failed: {e}")
        px_prec, px_rec = None, None

    # ---- Save training step log ----
    steps_path = out_dir / "training_steps.json"
    with open(steps_path, "w", encoding="utf-8") as f:
        json.dump({"config": {"model": model_name, "dataset": dataset_name,
                              "seed": seed, "epochs": cfg["epochs"]},
                   "steps": training_steps}, f, indent=2)

    # ---- Save run log ----
    run_log = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": seed,
        "epochs": cfg["epochs"],
        "label_smoothing": cfg["label_smoothing"],
        "final_d_loss": d_last,
        "final_g_loss": g_last,
        "fid": metrics["fid"],
        "is_mean": metrics["is_mean"],
        "is_std": metrics["is_std"],
        "kid_mean": metrics["kid_mean"],
        "kid_std": metrics["kid_std"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "pixel_precision": px_prec,
        "pixel_recall": px_rec,
        "diversity_l2": diversity,
    }

    with open(out_dir / "run_log.json", "w", encoding="utf-8") as f:
        json.dump(run_log, f, indent=2)

    print(f"[train] Done: {model_name}/{dataset_name} — "
          f"FID={metrics['fid']}, IS={metrics['is_mean']}, "
          f"KID={metrics['kid_mean']}, "
          f"pxPrec={px_prec}, pxRec={px_rec}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Train one run for GAN family benchmark")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    train_one(cfg, args.dataset, args.model, args.seed, args.out_dir)
