"""
train_gan_family.py ??GAN family benchmark trainer (paper-inspired).

Base models:
    - dcgan         : Radford et al. 2015 (DCGAN)
    - wgan_gp       : Gulrajani et al. 2017 (WGAN with Gradient Penalty)
    - sngan         : Miyato et al. 2018 (Spectral Normalization GAN)
    - diffusion_gan : Diffusion-GAN-inspired input-noise schedule (simplified)
    - dyngan        : DynGAN-inspired dynamic-temperature proxy (no clustering module)
    - improvedteq   : Improved Techniques subset (Feature Matching + One-sided Label Smoothing)

Note:
    Some baselines are simplified proxies and do not reimplement every component
    from the original papers. Main claims should be interpreted accordingly.

vfls plug-in variants (append _fixed or _warmup to any compatible base model):
    - dcgan_fixed, dcgan_warmup
  - sngan_fixed, sngan_warmup
  - wgan_gp_fixed, wgan_gp_warmup
  - diffusion_gan_fixed, diffusion_gan_warmup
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
        cfg = json.load(f)
    # Keep config file location so relative paths are resolved consistently
    # regardless of the shell's current working directory.
    cfg["__config_path__"] = str(Path(path).resolve())
    return cfg


vfls_COMPATIBLE_BASES = {
    "dcgan",
    "sngan",
    "wgan_gp",
    "diffusion_gan",
    # Experimental combo support (for appendix / exploratory tests)
    "improvedteq",
    "dyngan",
}

BASE_MODELS = {
    "dcgan",
    "sngan",
    "wgan_gp",
    "diffusion_gan",
    "improvedteq",
    "dyngan",
}


def parse_model_name(name):
    """Parse model name into (base_model, vfls_mode, overrides).

    Examples:
        'dcgan'                ??('dcgan', None, {})
        'sngan_fixed'          ??('sngan', 'fixed', {})
        'wgan_gp_warmup'       ??('wgan_gp', 'warmup', {})
        'dcgan_fixed_tau0.5'   ??('dcgan', 'fixed', {'vfls_tau': 0.5})
        'diffusion_gan_fixed'  ??('diffusion_gan', 'fixed', {})
        'improvedteq_fixed'    ??('improvedteq', 'fixed', {})
        'dyngan_warmup'        ??('dyngan', 'warmup', {})
    """
    # Check for vfls suffix
    for suffix in ('_warmup', '_fixed'):
        if suffix in name:
            base, tail = name.split(suffix, 1)
            mode = suffix[1:]

            # Handle V4 variant
            raw_base = base
            final_mode = mode
            if "_v4" in base:
                raw_base = base.replace("_v4", "")
                final_mode = "v4_" + mode

            # Valid forms: <base><suffix> or <base><suffix>_<modifiers>
            if tail and not tail.startswith('_'):
                raise ValueError(
                    f"Invalid model name '{name}'. Expected '{base}{suffix}' "
                    f"or '{base}{suffix}_<modifier>'."
                )

            if raw_base not in vfls_COMPATIBLE_BASES:
                raise ValueError(
                    f"Model '{name}' is invalid: '{raw_base}' does not support "
                    f"vfls suffixes (_fixed/_warmup). "
                    f"Allowed bases: {sorted(vfls_COMPATIBLE_BASES)}"
                )
            
            # Handle ablation overrides like _fixed_tau0.5
            overrides = {}
            if tail.startswith('_'):
                modifiers = tail.split('_')[1:]
                for m in modifiers:
                    if m.startswith('tau'):
                        overrides['vfls_tau'] = float(m[3:])
                    elif m.startswith('scaleup'):
                        overrides['vfls_scale_up_factor'] = float(m[7:])
                    elif m.startswith('scaledown'):
                        overrides['vfls_scale_down_factor'] = float(m[9:])
                    elif m.startswith('up'):
                        overrides['vfls_scale_up_factor'] = float(m[2:])
                    elif m.startswith('down'):
                        overrides['vfls_scale_down_factor'] = float(m[4:])
                    elif m:
                        raise ValueError(
                            f"Unknown modifier '{m}' in model '{name}'. "
                            "Supported modifiers: tau<num>, up<num>/scaleup<num>, "
                            "down<num>/scaledown<num>."
                        )
            
            return raw_base, final_mode, overrides

    if name not in BASE_MODELS:
        raise ValueError(
            f"Unknown model '{name}'. Allowed base models: {sorted(BASE_MODELS)}"
        )

    return name, None, {}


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
# Generator (shared across all models ??DCGAN architecture)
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
    (Salimans et al. 2016 ??Improved Techniques)."""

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
# vfls Controller (variance-feedback logit scaling)
# ---------------------------------------------------------------------------

class VFLSController:
    """
    RS-VFLS (Robust Sigmoid-based Variance-Focused Loss Scaling) controller.

    Adaptive temperature scaling for GAN generator training:

    1. Inverse Ratio: ratio = Var(sigmoid(real)) / (Var(sigmoid(fake)) + eps)
       Measures relative diversity rather than absolute variance.
       Clipped to [0, clip_max] to prevent early-training explosion.

    2. Input EMA: Smooths the clipped ratio signal for reactive yet stable control.

    3. Rectified Sigmoid: T = 1.0 + (T_max-1.0) * max(0, sig(beta*(r-tau))-0.5)*2
       Ensures T=1.0 (no intervention) below tau, smooth increase above.
    """

    def __init__(
        self,
        tau=1.5, T_max=2.0,
        ema_decay=0.95,
        beta=3.0,
        clip_max=5.0,
    ):
        self.tau = tau
        self.T = 1.0
        self.T_max = T_max
        self.ema_decay = ema_decay
        self.beta = beta
        self.clip_max = clip_max
        self._s_mean = None

    def step(self, logits_fake, var_real_sigmoid):
        with torch.no_grad():
            probs_fake = torch.sigmoid(logits_fake)
            s_fake_sig = float(probs_fake.var().item())

        denom = max(s_fake_sig, 1e-8)
        ratio_batch = var_real_sigmoid / denom

        # Clip to prevent early-training explosion
        ratio_clipped = min(ratio_batch, self.clip_max)

        # Smooth the input signal
        if self._s_mean is None:
            self._s_mean = ratio_clipped
        self._s_mean = self.ema_decay * self._s_mean + (1.0 - self.ema_decay) * ratio_clipped

        # Rectified Sigmoid
        z = self.beta * (self._s_mean - self.tau)
        z_clipped = max(min(z, 50.0), -50.0)
        raw_sig = 1.0 / (1.0 + math.exp(-z_clipped))
        scaled_penalty = max(0.0, (raw_sig - 0.5) * 2.0)
        self.T = 1.0 + (self.T_max - 1.0) * scaled_penalty

        return self.T, s_fake_sig, self._s_mean

    def scale(self, logits):
        return logits / self.T


class VFLSControllerV4:
    """
    VFLS V4 (Direction D): Deficit-VFLS.
    Combines V2's Log-Variance strength with V3's relative comparison logic.

    - Base Signal: log1p(Var(logits)) (Stable and aggressive)
    - Deficit: max(0, s_real_ema - s_fake_ema) (relative to real data dominance)
    - Threshold: deficit > tau (Calibration-ready)
    - Discrete Jump (*1.3) + Asymmetric Decay (V2 style)
    - Emergency Brake: Immediate T_max if D-loss drops below ratio of EMA.
    """

    def __init__(
        self,
        tau=0.1, T_max=2.0,
        ema_decay=0.95,
        k=5,
        emergency_ratio=0.3
    ):
        self.tau = tau
        self.T = 1.0
        self.T_max = T_max
        self.ema_decay = ema_decay
        self.k = k
        self.emergency_ratio = emergency_ratio

        self._s_real_ema = None
        self._s_fake_ema = None
        self._d_loss_ema = None
        self._low_var_count = 0

    def step(self, logits_fake, logits_real, d_loss=None):
        with torch.no_grad():
            # Log-Variance (V2 heritage)
            v_fake = float(logits_fake.var().item())
            v_real = float(logits_real.var().item())
            s_fake = math.log1p(max(v_fake, 0.0))
            s_real = math.log1p(max(v_real, 0.0))

        # EMA Tracking for both signals
        if self._s_fake_ema is None:
            self._s_fake_ema = s_fake
            self._s_real_ema = s_real
        self._s_fake_ema = self.ema_decay * self._s_fake_ema + (1.0 - self.ema_decay) * s_fake
        self._s_real_ema = self.ema_decay * self._s_real_ema + (1.0 - self.ema_decay) * s_real

        # Core logic: Deficit calculation (Direction D)
        deficit = max(0.0, self._s_real_ema - self._s_fake_ema)

        # Control Logic (V2 style jumps)
        if deficit > self.tau:
            self._low_var_count += 1
        else:
            self._low_var_count = 0

        if self._low_var_count >= self.k:
            self.T = min(self.T * 1.3, self.T_max)
        else:
            # Asymmetric decay (V2 style)
            # If deficit is low (real data isn't much better than fake), cool down
            if deficit < self.tau * 0.5:
                self.T = max(self.T * 0.995, 1.0)

        # Emergency Brake (Legacy V1/V2)
        if d_loss is not None:
            if self._d_loss_ema is None:
                self._d_loss_ema = d_loss
            else:
                self._d_loss_ema = 0.9 * self._d_loss_ema + 0.1 * d_loss

            if d_loss < self._d_loss_ema * self.emergency_ratio:
                self.T = self.T_max

        return self.T, deficit, self._s_fake_ema

    def scale(self, logits):
        return logits / self.T


# ---------------------------------------------------------------------------
# DynGAN Controller (distinct from VFLS ??more aggressive, mode-collapse focused)
# Per DynGAN (IEEE TPAMI 2024): detects collapsed samples via
# discriminator output thresholding ??triggers strong scale-up
# ---------------------------------------------------------------------------

class DynGANController:
    """Dynamic temperature controller inspired by DynGAN framework.
    Uses discriminator output statistics to detect mode collapse indicators
    and applies aggressive scale-up when detected."""

    def __init__(
        self,
        collapse_threshold=0.7,  # threshold for collapse detection
        T_init=1.0, T_min=1.0, T_max=3.0,
        scale_down_factor=0.99,   # faster down-scaling than VFLS
        scale_up_factor=1.5,      # stronger up-scaling than VFLS
        window_size=10,
    ):
        self.collapse_threshold = collapse_threshold
        self.T = T_init
        self.T_min = T_min
        self.T_max = T_max
        self.scale_down_factor = scale_down_factor
        self.scale_up_factor = scale_up_factor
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

        # Low diversity in discriminator outputs ??possible mode collapse
        if recent_div < self.collapse_threshold * 0.1:
            self.T = min(self.T * self.scale_up_factor, self.T_max)
        else:
            self.T = max(self.T * self.scale_down_factor, self.T_min)

        return self.T

    def scale(self, logits):
        return logits / self.T


# ---------------------------------------------------------------------------
# FID Sample Export
# ---------------------------------------------------------------------------

def export_fid_samples(G, device, nz, out_dir, n=10_000, batch_size=256):
    """Generate n images and save as individual PNGs for FID computation."""
    os.makedirs(out_dir, exist_ok=True)

    # Avoid stale or mixed caches when rerunning the same output directory.
    for fname in os.listdir(out_dir):
        if fname.endswith(".png"):
            try:
                os.remove(os.path.join(out_dir, fname))
            except OSError:
                pass

    G.eval()
    idx = 0
    with torch.no_grad():
        while idx < n:
            bs = min(batch_size, n - idx)
            z = torch.randn(bs, nz, 1, 1, device=device)
            imgs = G(z)
            imgs = (imgs + 1.0) / 2.0  # [-1,1] ??[0,1]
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

    meta_path = os.path.join(out_dir, "cache_meta.json")
    cache_ok = False
    if len(existing) >= n and os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
            if int(meta.get("n_images", -1)) >= n:
                cache_ok = True
        except Exception:
            cache_ok = False

    if cache_ok:
        print(f"[real_export] Already cached {len(existing)} images, skipping.")
        return out_dir

    # Refresh cache when metadata is missing or invalid.
    for fname in existing:
        try:
            os.remove(os.path.join(out_dir, fname))
        except OSError:
            pass

    count = 0
    for i in range(min(n, len(dataset))):
        img_t, _ = dataset[i]
        img_t = (img_t + 1.0) / 2.0  # [-1,1] ??[0,1]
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

    try:
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump({"n_images": count}, mf, indent=2)
    except OSError:
        pass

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

    cfg_path = Path(cfg.get("__config_path__", "")).resolve() if cfg.get("__config_path__") else None
    cfg_dir = cfg_path.parent if cfg_path else Path.cwd()
    data_root_raw = Path(cfg["data_root"])
    data_root = data_root_raw if data_root_raw.is_absolute() else (cfg_dir / data_root_raw).resolve()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_size = cfg["image_size"]
    ds = get_dataset(dataset_name, str(data_root), image_size)
    loader = DataLoader(
        ds, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg["num_workers"], drop_last=True)

    zdim = 128

    # ---- Parse model name into base architecture + VFLS mode ----
    base_model, vfls_mode, name_overrides = parse_model_name(model_name)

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
    # - improvedteq baseline keeps one-sided smoothing (real=0.9, fake=0.0)
    # - other baselines and VFLS arms use hard labels to isolate VFLS effect
    # - WGAN-GP family has no BCE target labels in critic objective
    if base_model == "improvedteq":
        # Salimans 2016: one-sided smoothing, fake stays 0.0
        real_lbl = 0.9
        fake_lbl = 0.0
    else:
        # Baselines and VFLS arms
        real_lbl = 1.0
        fake_lbl = 0.0

    if ls_enabled and base_model != "improvedteq":
        print(
            "[policy] label_smoothing is reserved for improvedteq baseline; "
            "ignored for this run to keep VFLS attribution clean."
        )

    # ---- Temperature controllers ----
    vfls_active = None
    dyngan_ctl = None

    # Robust param extraction: check both root and nested
    v_params = cfg.get("__temp_vfls_params__", cfg)
    
    if vfls_mode:
        if "v4" in vfls_mode:
            vfls_active = VFLSControllerV4(
                tau=v_params.get("vfls_tau", 0.1),
                T_max=v_params.get("vfls_t_max", 2.0),
                ema_decay=v_params.get("vfls_ema_decay", 0.95),
                k=v_params.get("vfls_k", 5)
            )
        else:
            vfls_active = VFLSController(
                tau=v_params.get("vfls_tau", 1.5),
                T_max=v_params.get("vfls_t_max", 2.0),
                ema_decay=v_params.get("vfls_ema_decay", 0.95),
                beta=v_params.get("vfls_beta", 3.0),
                clip_max=v_params.get("vfls_clip_max", 5.0)
            )

    if base_model == "dyngan":
        dyngan_ctl = DynGANController(
            collapse_threshold=0.7,
            T_init=cfg.get("dyngan_init_temperature", 1.0),
            T_min=1.0, T_max=3.0,
            scale_down_factor=0.99,
            scale_up_factor=1.5,
        )

    if vfls_mode is not None and base_model in {"improvedteq", "dyngan"}:
        print(
            f"[policy] running experimental combo: {base_model}+VFLS({vfls_mode}). "
            "Treat results as exploratory/appendix analysis."
        )

    warmup_epochs = cfg.get("vfls_warmup_epochs", 5)
    n_critic = cfg.get("wgan_n_critic", 5)  # WGAN-GP paper: 5
    gp_lambda = cfg.get("wgan_gp_lambda", 10.0)

    fixed_z = torch.randn(64, zdim, 1, 1, device=device)

    g_last = 0.0
    d_last = 0.0
    last_real_var_sig = 0.01  # Initial placeholder for Real variance
    training_steps = []
    global_step = 0

    print(f"[train] model={model_name} dataset={dataset_name} "
          f"seed={seed} epochs={cfg['epochs']} device={device}")

    # ---- Training Loop ----
    for epoch in range(cfg["epochs"]):
        # Diffusion GAN: linearly decay noise sigma
        sigma_start = cfg.get("diffusion_noise_start", 0.2)
        sigma_end = cfg.get("diffusion_noise_end", 0.0)
        frac = epoch / max(1, cfg["epochs"] - 1)
        sigma = sigma_start + (sigma_end - sigma_start) * frac

        # VFLS activation: fixed = always on, warmup = on after warmup_epochs
        vfls_active_now = None
        if vfls_mode in ["fixed", "v4_fixed"]:
            vfls_active_now = vfls_active
        elif vfls_mode in ["warmup", "v4_warmup"] and epoch >= warmup_epochs:
            vfls_active_now = vfls_active

        for step_i, (real, _) in enumerate(loader):
            real = real.to(device)
            bs = real.size(0)

            # === WGAN-GP specific training ===
            if base_model == "wgan_gp":
                # D step
                last_real_logits = None
                last_real_var_sig = 0.0
                for _ in range(n_critic):
                    opt_D.zero_grad()
                    z = torch.randn(bs, zdim, 1, 1, device=device)
                    fake = G(z).detach()
                    d_real = D(real)
                    d_fake = D(fake)
                    gp = gradient_penalty(D, real, fake, device)
                    d_loss = -torch.mean(d_real) + torch.mean(d_fake) + gp_lambda * gp
                    d_loss.backward()
                    opt_D.step()

                    # Capture the LAST D-step's logits/stats for G-step
                    with torch.no_grad():
                        last_real_logits = d_real.detach()
                        last_real_var_sig = float(torch.sigmoid(d_real).var().item())

                # G step
                opt_G.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z)
                d_fake_g = D(fake)

                if vfls_active_now is not None:
                    if isinstance(vfls_active_now, VFLSControllerV4):
                        T, s_t, r_ema = vfls_active_now.step(
                            d_fake_g.detach(),
                            last_real_logits,
                            d_loss=float(d_loss.item())
                        )
                    else:
                        T, s_t, r_ema = vfls_active_now.step(d_fake_g.detach(), last_real_var_sig)

                    logits_scaled = vfls_active_now.scale(d_fake_g)
                    g_loss = -torch.mean(logits_scaled)
                else:
                    g_loss = -torch.mean(d_fake_g)
                g_loss.backward()
                opt_G.step()

            # === Diffusion GAN ===
            elif base_model == "diffusion_gan":
                # D step
                last_real_logits = None
                last_real_var_sig = 0.0
                for _ in range(n_critic):
                    opt_D.zero_grad()
                    z = torch.randn(bs, zdim, 1, 1, device=device)
                    fake = G(z).detach()
                    real_noise = real + torch.randn_like(real) * sigma
                    fake_noise = fake + torch.randn_like(fake) * sigma
                    d_real = D(real_noise)
                    d_fake = D(fake_noise)
                    y_real = torch.full((bs,), real_lbl, device=device)
                    y_fake = torch.full((bs,), fake_lbl, device=device)
                    d_loss = bce(d_real, y_real) + bce(d_fake, y_fake)
                    d_loss.backward()
                    opt_D.step()

                    # Capture LAST D-step's logits/stats for G-step
                    with torch.no_grad():
                        last_real_logits = d_real.detach()
                        last_real_var_sig = float(torch.sigmoid(d_real).var().item())

                # G step
                opt_G.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z)
                fake_noise = fake + torch.randn_like(fake) * sigma
                d_fake_g = D(fake_noise)

                if vfls_active_now is not None:
                    if isinstance(vfls_active_now, VFLSControllerV4):
                        T, s_t, r_ema = vfls_active_now.step(
                            d_fake_g.detach(),
                            last_real_logits,
                            d_loss=float(d_loss.item())
                        )
                    else:
                        T, s_t, r_ema = vfls_active_now.step(d_fake_g.detach(), last_real_var_sig)

                    logits_scaled = vfls_active_now.scale(d_fake_g)
                    g_logits = logits_scaled
                else:
                    g_logits = d_fake_g
                g_loss = bce(g_logits,
                             torch.full((bs,), 1.0, device=device))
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

                # Keep track of Real variance for RS-VFLS
                with torch.no_grad():
                    last_real_var_sig = float(torch.sigmoid(d_real).var().item())

                # G step: Feature matching loss (Salimans 2016)
                opt_G.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z)
                feat_real = D.get_features(real).detach()
                feat_fake = D.get_features(fake)
                # L2 distance between mean feature activations
                feat_loss = ((feat_real.mean(0) - feat_fake.mean(0)) ** 2).sum()

                if vfls_active is not None:
                    # Experimental combo: feature matching + VFLS-scaled BCE auxiliary term
                    d_fake_g = D(fake)
                    T, s_t, r_ema = vfls_active.step(d_fake_g.detach(), last_real_var_sig)
                    g_logits = vfls_active.scale(d_fake_g)
                    aux_w = cfg.get("improvedteq_vfls_aux_weight", 0.5)
                    adv_aux = bce(g_logits, torch.full((bs,), 1.0, device=device))
                    g_loss = feat_loss + aux_w * adv_aux
                else:
                    g_loss = feat_loss

                g_loss.backward()
                opt_G.step()

            # === DynGAN ===
            elif base_model == "dyngan":
                # D step (standard)
                last_real_logits = None
                last_real_var_sig = 0.0
                for _ in range(n_critic):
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

                    # Capture LAST D-step's logits/stats for G-step
                    with torch.no_grad():
                        last_real_logits = d_real.detach()
                        last_real_var_sig = float(torch.sigmoid(d_real).var().item())

                # G step with dynamic temperature
                opt_G.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z)
                d_fake_g = D(fake)
                g_logits = dyngan_ctl.scale(d_fake_g)

                if vfls_active_now is not None:
                    # Experimental combo: apply VFLS after DynGAN scaling
                    if isinstance(vfls_active_now, VFLSControllerV4):
                        T, s_t, r_ema = vfls_active_now.step(
                            g_logits.detach(),
                            last_real_logits,
                            d_loss=float(d_loss.item())
                        )
                    else:
                        T, s_t, r_ema = vfls_active_now.step(g_logits.detach(), last_real_var_sig)

                    g_logits = vfls_active_now.scale(g_logits)

                g_loss = bce(g_logits,
                             torch.full((bs,), 1.0, device=device))
                g_loss.backward()
                opt_G.step()

            # DCGAN / SNGAN (+ optional VFLS)
            else:
                last_real_logits = None
                last_real_var_sig = 0.0

                # D step
                for _ in range(n_critic):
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

                    # Always capture the LAST D-step's logits/stats for G-step
                    with torch.no_grad():
                        last_real_logits = d_real.detach()
                        last_real_var_sig = float(torch.sigmoid(d_real).var().item())

                # G step
                opt_G.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z)
                d_fake_g = D(fake)

                if vfls_active is not None:
                    # VFLS-augmented model
                    if isinstance(vfls_active, VFLSControllerV4):
                        T, s_t, r_ema = vfls_active.step(
                            d_fake_g.detach(),
                            last_real_logits,
                            d_loss=float(d_loss.item())
                        )
                    else:
                        # Legacy/V3 mode (sigmoid variance)
                        T, s_t, r_ema = vfls_active.step(d_fake_g.detach(), last_real_var_sig)

                    logits_scaled = vfls_active.scale(d_fake_g)
                    g_loss = bce(
                        logits_scaled,
                        torch.full((bs,), 1.0, device=device))
                else:
                    # Pure base model (DCGAN / SNGAN)
                    g_loss = bce(
                        d_fake_g,
                        torch.full((bs,), 1.0, device=device))

                g_loss.backward()
                opt_G.step()

            g_last = float(g_loss.item())
            d_last = float(d_loss.item())
            global_step += 1

            # Get current T and S for logging
            T_log = 1.0
            s_ema_log = 0.0
            deficit_log = 0.0
            
            vfls_active_now = vfls_active
            if vfls_active_now is not None:
                T_log = vfls_active_now.T
                if isinstance(vfls_active_now, VFLSControllerV4):
                    s_ema_log = vfls_active_now._s_fake_ema or 0.0
                    deficit_log = max(0.0, (vfls_active_now._s_real_ema or 0.0) - (vfls_active_now._s_fake_ema or 0.0))
                else:
                    s_ema_log = vfls_active_now._s_mean or 0.0

            if dyngan_ctl is not None and base_model == "dyngan":
                # Add dyngan multiplier if combined
                T_log *= dyngan_ctl.T

            training_steps.append({
                "epoch": epoch,
                "step": step_i,
                "global_step": global_step,
                "loss_D": round(d_last, 6),
                "loss_G": round(g_last, 6),
                "T": round(T_log, 6),
                "S_ema": round(s_ema_log, 6),
                "Deficit": round(deficit_log, 6),
                "VarRealSig": round(last_real_var_sig, 6),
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
    real_cache_dir = (
        data_root
        / f"{dataset_name}_{image_size}px_real_cache"
    )
    export_real_images(ds, str(real_cache_dir), n=n_fid)

    # ---- Compute metrics ----
    n_real = len([f for f in os.listdir(real_cache_dir) if f.endswith(".png")])
    n_gen = len([f for f in os.listdir(fid_dir) if f.endswith(".png")])
    print(f"[metrics] Computing metrics for {model_name}/{dataset_name}...")
    print(f"[metrics] real_dir={real_cache_dir} (png={n_real})")
    print(f"[metrics] gen_dir={fid_dir} (png={n_gen})")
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
        "base_model": base_model,
        "vfls_mode": vfls_mode,
        "experimental_combo": bool(
            vfls_mode is not None and base_model in {"improvedteq", "dyngan"}
        ),
        "seed": seed,
        "epochs": cfg["epochs"],
        "label_smoothing": cfg["label_smoothing"],
        "effective_labels": {
            "real": real_lbl,
            "fake": fake_lbl,
        },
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

    print(f"[train] Done: {model_name}/{dataset_name} ??"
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
