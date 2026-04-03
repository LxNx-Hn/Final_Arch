"""
train_gan_family.py - GAN benchmark trainer (DCGAN/SNGAN only policy).

Comparison policy:
        - dcgan : Radford et al. 2015 (DCGAN)
        - sngan : Miyato et al. 2018 (Spectral Normalization GAN)

Notes:
        - Non-DC/SN families are not supported in this trainer.
        - vfls variants support V1/V2/V4/V5A/V5B controllers via model names:
            dcgan_v1_fixed,
            sngan_v1_fixed,
            dcgan_v2_fixed,
            sngan_v2_fixed,
            dcgan_v2legacy_fixed,
            sngan_v2legacy_fixed,
            dcgan_v4_fixed,
            sngan_v4_fixed,
            sngan_v5a_fixed,
            sngan_v5b_fixed.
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
import torch.nn.functional as F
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
        if getattr(m, "bias", None) is not None:
            nn.init.constant_(m.bias.data, 0.0)
    elif "Linear" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if getattr(m, "bias", None) is not None:
            nn.init.constant_(m.bias.data, 0.0)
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


def infer_suite_root(cfg_path):
    """Infer suite root by finding the ancestor that contains scripts/trainers."""
    if cfg_path is not None:
        for parent in [cfg_path.parent, *cfg_path.parents]:
            if (parent / "scripts").is_dir() and (parent / "trainers").is_dir():
                return parent.resolve()
    return Path.cwd().resolve()


vfls_COMPATIBLE_BASES = {
    "dcgan",
    "sngan",
}

BASE_MODELS = {
    "dcgan",
    "sngan",
}

# Public-facing revision aliases used in papers/docs while keeping
# backwards compatibility with legacy model ids.
BASE_MODEL_ALIASES = {
    "dcgan_r5": "dcgan",
    "sngan_r5": "sngan",
}

_SSL_DOWNLOAD_PATCHED = False


def maybe_enable_insecure_ssl_download():
    """Optionally disable SSL verification for dataset download only.

    Default behavior remains secure (verification ON). This fallback is
    activated only when ALLOW_INSECURE_SSL_DOWNLOAD is explicitly set.
    """
    global _SSL_DOWNLOAD_PATCHED
    if _SSL_DOWNLOAD_PATCHED:
        return

    flag = os.getenv("ALLOW_INSECURE_SSL_DOWNLOAD", "0").strip().lower()
    if flag not in {"1", "true", "yes", "on"}:
        _SSL_DOWNLOAD_PATCHED = True
        return

    try:
        import ssl

        ssl._create_default_https_context = ssl._create_unverified_context
        print(
            "[warn] ALLOW_INSECURE_SSL_DOWNLOAD=1: "
            "SSL verification is disabled for dataset downloads."
        )
    except Exception as e:
        print(f"[warn] failed to apply insecure SSL fallback: {e}")
    finally:
        _SSL_DOWNLOAD_PATCHED = True


def parse_model_name(name):
    """Parse model name into (base_model, vfls_mode, overrides).

    Examples:
        'dcgan'                -> ('dcgan', None, {})
        'dcgan_r5'             -> ('dcgan', None, {})
        'sngan_fixed'          -> ('sngan', 'fixed', {})
        'sngan_r5_fixed_tau0.6'-> ('sngan', 'v1_fixed', {'vfls_tau': 0.6})
        'sngan_r2_fixed_tau0.2'-> ('sngan', 'v2legacy_fixed', {'vfls_tau': 0.2})
        'sngan_r4_fixed_tau0.2'-> ('sngan', 'v4_fixed', {'vfls_tau': 0.2})
        'sngan_r5a_fixed_tau0.01'-> ('sngan', 'v5a_fixed', {'vfls_tau': 0.01})
        'sngan_r5b_fixed_tau0.4' -> ('sngan', 'v5b_fixed', {'vfls_tau': 0.4})
        'dcgan_v1_fixed'       -> ('dcgan', 'v1_fixed', {})
        'dcgan_v2_fixed'       -> ('dcgan', 'v2_fixed', {})
        'sngan_v2_fixed'       -> ('sngan', 'v2_fixed', {})
        'dcgan_v2legacy_fixed' -> ('dcgan', 'v2legacy_fixed', {})
        'dcgan_v4_fixed'       -> ('dcgan', 'v4_fixed', {})
        'dcgan_fixed_tau0.5'   -> ('dcgan', 'fixed', {'vfls_tau': 0.5})
    """

    def _strip_suffix(raw_base, suffix, mapped_prefix):
        if raw_base.endswith(suffix):
            return raw_base[: -len(suffix)], f"{mapped_prefix}_fixed"
        return None

    # Check for vfls suffix
    for suffix in ('_fixed',):
        if suffix in name:
            base, tail = name.split(suffix, 1)
            mode = suffix[1:]

            # Handle explicit controller version suffix in base name.
            raw_base = base
            final_mode = mode
            # Legacy v-series aliases.
            legacy_mapped = (
                _strip_suffix(raw_base, "_v2legacy", "v2legacy")
                or _strip_suffix(raw_base, "_v1", "v1")
                or _strip_suffix(raw_base, "_v2", "v2")
                or _strip_suffix(raw_base, "_v4", "v4")
                or _strip_suffix(raw_base, "_v5a", "v5a")
                or _strip_suffix(raw_base, "_v5b", "v5b")
            )

            # Public revision aliases (R-series).
            revision_mapped = (
                _strip_suffix(raw_base, "_r5a", "v5a")
                or _strip_suffix(raw_base, "_r5b", "v5b")
                or _strip_suffix(raw_base, "_r2", "v2legacy")
                or _strip_suffix(raw_base, "_r4", "v4")
                or _strip_suffix(raw_base, "_r5", "v1")
            )

            mapped = revision_mapped or legacy_mapped
            if mapped is not None:
                raw_base, final_mode = mapped

            # Valid forms: <base><suffix> or <base><suffix>_<modifiers>
            if tail and not tail.startswith('_'):
                raise ValueError(
                    f"Invalid model name '{name}'. Expected '{base}{suffix}' "
                    f"or '{base}{suffix}_<modifier>'."
                )

            if raw_base not in vfls_COMPATIBLE_BASES:
                raise ValueError(
                    f"Model '{name}' is invalid: '{raw_base}' does not support "
                    f"vfls suffixes (_fixed). "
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

    # Accept public baseline aliases while keeping runtime base ids stable.
    normalized_name = BASE_MODEL_ALIASES.get(name, name)

    if normalized_name not in BASE_MODELS:
        raise ValueError(
            f"Unknown model '{name}'. Allowed base models: {sorted(BASE_MODELS)}"
        )

    return normalized_name, None, {}


# ---------------------------------------------------------------------------
# Dataset Loader
# ---------------------------------------------------------------------------

def get_dataset(name, root, image_size):
    maybe_enable_insecure_ssl_download()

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
        try:
            return torchvision.datasets.MNIST(
                root=root, train=True, download=False, transform=tf_gray)
        except Exception as e:
            raise SystemExit(
                "MNIST not found or corrupted. "
                "Run: bash scripts/download_data.sh --config configs/suite_config_final.json"
            ) from e
    if name == "fashion_mnist":
        try:
            return torchvision.datasets.FashionMNIST(
                root=root, train=True, download=False, transform=tf_gray)
        except Exception as e:
            raise SystemExit(
                "FashionMNIST not found or corrupted. "
                "Run: bash scripts/download_data.sh --config configs/suite_config_final.json"
            ) from e
    if name == "cifar10":
        try:
            return torchvision.datasets.CIFAR10(
                root=root, train=True, download=False, transform=tf)
        except Exception as e:
            raise SystemExit(
                "CIFAR-10 not found or corrupted. "
                "Run: bash scripts/download_data.sh --config configs/suite_config_final.json"
            ) from e
    if name == "svhn":
        try:
            return torchvision.datasets.SVHN(
                root=root, split="train", download=False, transform=tf)
        except Exception as e:
            raise SystemExit(
                "SVHN not found or corrupted. "
                "Run: bash scripts/download_data.sh --config configs/suite_config_final.json"
            ) from e
    if name == "celeba":
        try:
            return torchvision.datasets.CelebA(
                root=root, split="train", download=False, transform=tf)
        except Exception as e:
            raise SystemExit(
                "CelebA not found or corrupted. "
                "Run: bash scripts/download_data.sh --datasets celeba"
            ) from e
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
    def __init__(self, nz=128, ngf=64, nc=3, image_size=32):
        super().__init__()
        if image_size != 32:
            raise ValueError(
                f"Generator is currently fixed to image_size=32 (got {image_size}). "
                "64x64 path is reserved for future high-resolution extension."
            )

        # 1x1 -> 4 -> 8 -> 16 -> 32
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
            # Keep spatial size and project to RGB.
            nn.ConvTranspose2d(ngf, nc, 3, 1, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


# ---------------------------------------------------------------------------
# Discriminator variants
# ---------------------------------------------------------------------------

class Discriminator(nn.Module):
    """
    Discriminator variants.

    - DCGAN path (`use_sn=False`): classic DCGAN discriminator.
        - SNGAN path (`use_sn=True`): Miyato-2018 style stacked conv discriminator
            (32x32 input) with a flatten + linear head.
    """

    def __init__(self, ndf=64, nc=3, use_sn=False, image_size=32):
        super().__init__()

        def conv(i, o, k, s, p):
            # SN path follows original SNGAN convention with bias=True.
            bias = True if use_sn else False
            layer = nn.Conv2d(i, o, k, s, p, bias=bias)
            return spectral_norm(layer) if use_sn else layer

        if use_sn:
            # Original Miyato-2018 SN-GAN discriminator configuration assumes
            # 32x32 input and ends with Linear(512*4*4, 1).
            if image_size != 32:
                raise ValueError(
                    f"SNGAN discriminator expects image_size=32, got {image_size}."
                )

            self.features = nn.Sequential(
                conv(nc, ndf, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf, ndf, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf, ndf * 2, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf * 2, ndf * 2, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf * 2, ndf * 4, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf * 4, ndf * 4, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf * 4, ndf * 8, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
            )

            linear = nn.Linear(ndf * 8 * 4 * 4, 1, bias=True)
            self.head = spectral_norm(linear)
            self.net = None
        else:
            if image_size != 32:
                raise ValueError(
                    f"DCGAN discriminator is currently fixed to image_size=32 (got {image_size}). "
                    "64x64 path is reserved for future high-resolution extension."
                )

            layers = [
                # Input layer: no BatchNorm per DCGAN paper
                conv(nc, ndf, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=True),
            ]

            layers += [
                conv(ndf, ndf * 2, 4, 2, 1),
                nn.BatchNorm2d(ndf * 2),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf * 2, ndf * 4, 4, 2, 1),
                nn.BatchNorm2d(ndf * 4),
                nn.LeakyReLU(0.2, inplace=True),
                conv(ndf * 4, 1, 4, 1, 0),
            ]

            self.net = nn.Sequential(*layers)
            self.features = None
            self.head = None

    def forward(self, x):
        if self.net is not None:
            return self.net(x).view(-1)
        h = self.features(x)
        h = h.view(h.size(0), -1)
        return self.head(h).view(-1)


# ---------------------------------------------------------------------------
# VFLS Controller (Deficit-VFLS: variance-feedback logit scaling)
# ---------------------------------------------------------------------------

class VFLSController:
    """
    Deficit-VFLS: Variance-Feedback Logit Scaling controller.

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
        self._last_brake_triggered = False

    def step(self, logits_fake, logits_real, d_loss=None):
        self._last_brake_triggered = False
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
                self._last_brake_triggered = True

        return self.T, deficit, self._s_fake_ema

    def scale(self, logits):
        return logits / self.T


class VFLSV1Controller:
    """
    Historical V1 controller (baseline anchor + asymmetric decay + emergency).

    Signal:
        s = Var(logits_fake)
        s_norm = EMA(s) / baseline

    Update:
        if s_norm < tau for k steps and cooldown is satisfied:
            T <- min(T * scale_up_factor, T_max)
        elif s_norm > safe_zone:
            T <- max(T * scale_down_factor, 1.0)

    Emergency:
        if d_loss < emergency_ratio * EMA(d_loss):
            T <- T_max
    """

    def __init__(
        self,
        tau=0.8,
        T_max=2.0,
        ema_decay=0.95,
        k=5,
        cooldown=20,
        scale_up_factor=1.3,
        scale_down_factor=0.995,
        baseline_steps=50,
        safe_zone=1.2,
        d_loss_ema_decay=0.95,
        emergency_ratio=0.3,
    ):
        self.tau = tau
        self.T = 1.0
        self.T_max = T_max
        self.ema_decay = ema_decay
        self.k = k
        self.cooldown = cooldown
        self.scale_up_factor = scale_up_factor
        self.scale_down_factor = scale_down_factor
        self.baseline_steps = baseline_steps
        self.safe_zone = safe_zone
        self.d_loss_ema_decay = d_loss_ema_decay
        self.emergency_ratio = emergency_ratio

        self._s_ema = None
        self._s_baseline = None
        self._baseline_buffer = []
        self._low_var_count = 0
        self._steps_since_scale_up = cooldown

        self._d_loss_ema = None
        self._emergency_active = False
        self._last_brake_triggered = False

        self._last_s = 0.0
        self._last_s_norm = 1.0

    def step(self, logits_fake, logits_real=None, d_loss=None):
        self._last_brake_triggered = False
        del logits_real
        with torch.no_grad():
            s = float(logits_fake.var().item())

        # Emergency brake (V1 behavior).
        if d_loss is not None and d_loss > 0:
            if self._d_loss_ema is None:
                self._d_loss_ema = d_loss
            self._d_loss_ema = (
                self.d_loss_ema_decay * self._d_loss_ema
                + (1.0 - self.d_loss_ema_decay) * d_loss
            )

            if d_loss < self._d_loss_ema * self.emergency_ratio:
                self.T = self.T_max
                self._emergency_active = True
                self._last_brake_triggered = True
                self._low_var_count = 0
                self._last_s = s
                self._last_s_norm = 0.0
                return self.T, self._last_s_norm, self._s_ema

            # Release emergency mode once D loss recovers sufficiently.
            if self._emergency_active and d_loss > self._d_loss_ema * 0.6:
                self._emergency_active = False

        if self._emergency_active:
            self._last_s = s
            self._last_s_norm = 0.0
            return self.T, self._last_s_norm, self._s_ema

        # Absolute baseline anchor collection.
        if self._s_baseline is None:
            self._baseline_buffer.append(s)
            if len(self._baseline_buffer) >= self.baseline_steps:
                self._s_baseline = max(float(np.mean(self._baseline_buffer)), 1e-6)
            self._last_s = s
            self._last_s_norm = 1.0
            return self.T, self._last_s_norm, self._s_ema

        if self._s_ema is None:
            self._s_ema = s
        self._s_ema = self.ema_decay * self._s_ema + (1.0 - self.ema_decay) * s

        s_norm = self._s_ema / (self._s_baseline + 1e-8)

        if s_norm < self.tau:
            self._low_var_count += 1
        else:
            self._low_var_count = 0

        if self._low_var_count >= self.k and self._steps_since_scale_up >= self.cooldown:
            self.T = min(self.T * self.scale_up_factor, self.T_max)
            self._low_var_count = 0
            self._steps_since_scale_up = 0
        else:
            if s_norm > self.safe_zone:
                self.T = max(self.T * self.scale_down_factor, 1.0)
            self._steps_since_scale_up += 1

        self._last_s = s
        self._last_s_norm = s_norm
        return self.T, self._last_s_norm, self._s_ema

    def scale(self, logits):
        return logits / self.T


class VFLSV2Controller:
    """
    Legacy V2 controller used in the best historical DCGAN/CIFAR result.

    Signal:
        s = log1p(Var(logits_fake))
        s_norm = clip(s / EMA(s), 0, signal_clip)

    Update:
        if s_norm < tau for k steps: T <- min(T * scale_up_factor, T_max)
        else: T <- max(T * scale_down_factor, 1.0)

    Generator loss:
        L = T * BCEWithLogits(logits / T, 1)
        (compensated scaling, as documented for V2)
    """

    def __init__(
        self,
        tau=0.8,
        T_max=2.0,
        ema_decay=0.95,
        k=5,
        scale_up_factor=1.3,
        scale_down_factor=0.995,
        signal_clip=3.0,
    ):
        self.tau = tau
        self.T = 1.0
        self.T_max = T_max
        self.ema_decay = ema_decay
        self.k = k
        self.scale_up_factor = scale_up_factor
        self.scale_down_factor = scale_down_factor
        self.signal_clip = signal_clip

        self._s_ema = None
        self._low_var_count = 0
        self._last_s = 0.0
        self._last_s_norm = 1.0
        self._last_brake_triggered = False

    def step(self, logits_fake, logits_real=None, d_loss=None):
        self._last_brake_triggered = False
        del logits_real, d_loss
        with torch.no_grad():
            s_raw = float(logits_fake.var(unbiased=False).item())
            s = math.log1p(max(s_raw, 0.0))

        if self._s_ema is None:
            self._s_ema = s
        self._s_ema = self.ema_decay * self._s_ema + (1.0 - self.ema_decay) * s

        s_norm = s / (self._s_ema + 1e-8)
        s_norm = max(0.0, min(self.signal_clip, s_norm))

        if s_norm < self.tau:
            self._low_var_count += 1
        else:
            self._low_var_count = 0

        if self._low_var_count >= self.k:
            self.T = min(self.T * self.scale_up_factor, self.T_max)
            self._low_var_count = 0
        else:
            self.T = max(self.T * self.scale_down_factor, 1.0)

        self._last_s = s
        self._last_s_norm = s_norm
        return self.T, s_norm, self._s_ema

    def scale(self, logits):
        return logits / self.T

    def generator_loss(self, logits, target):
        return self.T * F.binary_cross_entropy_with_logits(logits / self.T, target)


class VFLSV2LegacyController:
    """
    fc13599-style V2 controller kept for strict historical comparison.

    Differences vs current V2 mode:
        - reheating is cooldown-gated
        - every non-reheat step applies scale-down
    """

    def __init__(
        self,
        tau=0.8,
        T_max=2.0,
        ema_decay=0.95,
        k=5,
        cooldown=20,
        scale_up_factor=1.3,
        scale_down_factor=0.995,
        signal_clip=3.0,
    ):
        self.tau = tau
        self.T = 1.0
        self.T_max = T_max
        self.ema_decay = ema_decay
        self.k = k
        self.cooldown = cooldown
        self.scale_up_factor = scale_up_factor
        self.scale_down_factor = scale_down_factor
        self.signal_clip = signal_clip

        self._s_ema = None
        self._low_var_count = 0
        self._steps_since_scale_up = cooldown
        self._last_s = 0.0
        self._last_s_norm = 1.0
        self._last_brake_triggered = False

    def step(self, logits_fake, logits_real=None, d_loss=None):
        self._last_brake_triggered = False
        del logits_real, d_loss
        with torch.no_grad():
            s_raw = float(logits_fake.var(unbiased=False).item())
            s = math.log1p(max(s_raw, 0.0))

        if self._s_ema is None:
            self._s_ema = s if s > 0 else 1.0
        self._s_ema = self.ema_decay * self._s_ema + (1.0 - self.ema_decay) * s

        s_norm = s / (self._s_ema + 1e-8)
        s_norm = max(0.0, min(self.signal_clip, s_norm))

        if s_norm < self.tau:
            self._low_var_count += 1
        else:
            self._low_var_count = 0

        if self._low_var_count >= self.k and self._steps_since_scale_up >= self.cooldown:
            self.T = min(self.T * self.scale_up_factor, self.T_max)
            self._low_var_count = 0
            self._steps_since_scale_up = 0
        else:
            self.T = max(self.T * self.scale_down_factor, 1.0)
            self._steps_since_scale_up += 1

        self._last_s = s
        self._last_s_norm = s_norm
        return self.T, s_norm, self._s_ema

    def scale(self, logits):
        return logits / self.T

    def generator_loss(self, logits, target):
        return self.T * F.binary_cross_entropy_with_logits(logits / self.T, target)


class VFLSV5AController:
    """
    V5A: 이중 EMA(fast/slow) 차이로 s_fake 하락 추세 감지.

    Signal:
        s_fake      = log1p(Var(logits_fake))
        fast_ema    = EMA(s_fake, decay=ema_decay_fast)   # 단기 추세
        slow_ema    = EMA(s_fake, decay=ema_decay_slow)   # 장기 기준선
        delta       = fast_ema - slow_ema

    해석:
        delta < 0  → 단기 추세가 장기 기준보다 낮음 = 하락 추세
        delta ≈ 0  → 안정 (fast ≈ slow)
        delta > 0  → 회복 중

    Update:
        if delta < -tau for k consecutive steps: T <- min(T * scale_up_factor, T_max)
        else (delta >= -tau):                    T <- max(T * scale_down_factor, 1.0)

    Emergency:
        if d_loss < emergency_ratio * EMA(d_loss): T <- T_max

    로깅: _s_fake_ema = fast_ema (S_ema 컬럼), _last_signal = delta (Deficit 컬럼)
    """

    def __init__(
        self,
        tau=0.01,
        T_max=2.0,
        ema_decay_fast=0.95,
        ema_decay_slow=0.99,
        k=5,
        scale_up_factor=1.3,
        scale_down_factor=0.995,
        emergency_ratio=0.3,
    ):
        self.tau = tau
        self.T = 1.0
        self.T_max = T_max
        self.ema_decay_fast = ema_decay_fast
        self.ema_decay_slow = ema_decay_slow
        self.k = k
        self.scale_up_factor = scale_up_factor
        self.scale_down_factor = scale_down_factor
        self.emergency_ratio = emergency_ratio

        self._s_fake_ema_fast = None  # fast EMA (단기)
        self._s_fake_ema_slow = None  # slow EMA (장기 기준선)
        self._s_fake_ema = None       # fast EMA alias (로깅 호환)
        self._d_loss_ema = None
        self._low_var_count = 0
        self._last_brake_triggered = False
        self._last_signal = 0.0  # 마지막 delta 값 (로깅용)

    def step(self, logits_fake, logits_real=None, d_loss=None):
        self._last_brake_triggered = False
        with torch.no_grad():
            v_fake = float(logits_fake.var().item())
            s_fake = math.log1p(max(v_fake, 0.0))

        # 워밍업: 두 EMA 모두 현재 값으로 초기화 → delta = 0
        if self._s_fake_ema_fast is None:
            self._s_fake_ema_fast = s_fake
            self._s_fake_ema_slow = s_fake
            self._s_fake_ema = s_fake
            self._last_signal = 0.0
            return self.T, 0.0, self._s_fake_ema

        self._s_fake_ema_fast = (
            self.ema_decay_fast * self._s_fake_ema_fast
            + (1.0 - self.ema_decay_fast) * s_fake
        )
        self._s_fake_ema_slow = (
            self.ema_decay_slow * self._s_fake_ema_slow
            + (1.0 - self.ema_decay_slow) * s_fake
        )
        self._s_fake_ema = self._s_fake_ema_fast  # 로깅 호환 alias

        delta = self._s_fake_ema_fast - self._s_fake_ema_slow
        self._last_signal = delta

        if delta < -self.tau:
            self._low_var_count += 1
        else:
            self._low_var_count = 0

        if self._low_var_count >= self.k:
            self.T = min(self.T * self.scale_up_factor, self.T_max)
        else:
            # delta >= -tau: 안정 또는 회복 → 비대칭 감쇠
            self.T = max(self.T * self.scale_down_factor, 1.0)

        # Emergency brake
        if d_loss is not None:
            if self._d_loss_ema is None:
                self._d_loss_ema = d_loss
            else:
                self._d_loss_ema = 0.9 * self._d_loss_ema + 0.1 * d_loss
            if d_loss < self._d_loss_ema * self.emergency_ratio:
                self.T = self.T_max
                self._last_brake_triggered = True

        return self.T, delta, self._s_fake_ema

    def scale(self, logits):
        return logits / self.T


class VFLSV5BController:
    """
    V5B: s_fake/s_real ratio로 G의 상대적 다양성 감지.

    Signal:
        s_fake = log1p(Var(logits_fake))
        s_real = log1p(Var(logits_real))
        ratio  = s_fake_ema / (s_real_ema + 1e-8)

    Update:
        if ratio < tau for k consecutive steps: T <- min(T * scale_up_factor, T_max)
        else (ratio >= tau):                    T <- max(T * scale_down_factor, 1.0)

    Emergency:
        if d_loss < emergency_ratio * EMA(d_loss): T <- T_max

    V3와의 차이: sigmoid 공간이 아닌 logit 분산 공간의 ratio → 포화 없음.
    MNIST 베이스라인 안정 구간 기준: ratio ~0.44~0.51
    tau 후보: 0.30 / 0.35 / 0.40
    """

    def __init__(
        self,
        tau=0.35,
        T_max=2.0,
        ema_decay=0.95,
        k=5,
        scale_up_factor=1.3,
        scale_down_factor=0.995,
        emergency_ratio=0.3,
    ):
        self.tau = tau
        self.T = 1.0
        self.T_max = T_max
        self.ema_decay = ema_decay
        self.k = k
        self.scale_up_factor = scale_up_factor
        self.scale_down_factor = scale_down_factor
        self.emergency_ratio = emergency_ratio

        self._s_fake_ema = None
        self._s_real_ema = None
        self._d_loss_ema = None
        self._low_var_count = 0
        self._last_brake_triggered = False
        self._last_signal = 0.0  # holds last ratio for logging

    def step(self, logits_fake, logits_real=None, d_loss=None):
        self._last_brake_triggered = False
        with torch.no_grad():
            v_fake = float(logits_fake.var().item())
            s_fake = math.log1p(max(v_fake, 0.0))
            if logits_real is not None:
                v_real = float(logits_real.var().item())
                s_real = math.log1p(max(v_real, 0.0))
            else:
                s_real = 1.0  # fallback (should not occur in normal training)

        # Warm-up: first call initializes EMAs
        if self._s_fake_ema is None:
            self._s_fake_ema = s_fake
            self._s_real_ema = s_real
            ratio = self._s_fake_ema / (self._s_real_ema + 1e-8)
            self._last_signal = ratio
            return self.T, ratio, self._s_fake_ema

        self._s_fake_ema = (
            self.ema_decay * self._s_fake_ema + (1.0 - self.ema_decay) * s_fake
        )
        self._s_real_ema = (
            self.ema_decay * self._s_real_ema + (1.0 - self.ema_decay) * s_real
        )
        ratio = self._s_fake_ema / (self._s_real_ema + 1e-8)
        self._last_signal = ratio

        if ratio < self.tau:
            self._low_var_count += 1
        else:
            self._low_var_count = 0

        if self._low_var_count >= self.k:
            self.T = min(self.T * self.scale_up_factor, self.T_max)
        else:
            # ratio >= tau: G 다양성 충분 → asymmetric decay
            self.T = max(self.T * self.scale_down_factor, 1.0)

        # Emergency brake
        if d_loss is not None:
            if self._d_loss_ema is None:
                self._d_loss_ema = d_loss
            else:
                self._d_loss_ema = 0.9 * self._d_loss_ema + 0.1 * d_loss
            if d_loss < self._d_loss_ema * self.emergency_ratio:
                self.T = self.T_max
                self._last_brake_triggered = True

        return self.T, ratio, self._s_fake_ema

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
    suite_root = infer_suite_root(cfg_path)
    data_root_raw = Path(cfg["data_root"])
    data_root = data_root_raw if data_root_raw.is_absolute() else (suite_root / data_root_raw).resolve()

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

    # ---- Build model architecture (dcgan/sngan only) ----
    G = Generator(nz=zdim, image_size=image_size).to(device)
    G.apply(_weights_init)

    if base_model == "sngan":
        D = Discriminator(use_sn=True, image_size=image_size).to(device)
    else:
        D = Discriminator(use_sn=False).to(device)
    D.apply(_weights_init)

    # Loss/optimizer policy:
    # - DCGAN: classic BCE + Adam(0.5, 0.999)
    # - SNGAN: hinge + Adam(0.0, 0.9) (paper-aligned common setting)
    if base_model == "sngan":
        adv_loss_type = "hinge"
        opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.0, 0.9))
        opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.0, 0.9))
    else:
        adv_loss_type = "bce"
        opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
        opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

    bce = nn.BCEWithLogitsLoss()

    # ---- Label smoothing setup ----
    ls = cfg["label_smoothing"]
    ls_enabled = ls.get("enabled", False)

    # Policy: official comparison uses hard labels for dcgan/sngan.
    real_lbl = 1.0
    fake_lbl = 0.0

    if ls_enabled:
        print(
            "[policy] label_smoothing is ignored in dcgan/sngan-only benchmark "
            "to keep VFLS attribution clean."
        )

    # ---- Temperature controllers ----
    vfls_active = None
    v2legacy_force_n_critic = None

    # Robust param extraction: check both root and nested
    v_params = cfg.get("__temp_vfls_params__", cfg)
    if name_overrides:
        v_params = {**v_params, **name_overrides}

    # Mode-aware aliasing so model suffix overrides (tau/up/down) apply to
    # V2/V2legacy families as well.
    if vfls_mode and "vfls_tau" in name_overrides:
        if vfls_mode.startswith("v2legacy_"):
            v_params["v2legacy_tau"] = name_overrides["vfls_tau"]
        elif vfls_mode.startswith("v1_"):
            v_params["v1_tau"] = name_overrides["vfls_tau"]
        elif vfls_mode.startswith("v2_"):
            v_params["v2_tau"] = name_overrides["vfls_tau"]
        elif vfls_mode.startswith("v5a_"):
            v_params["v5a_tau"] = name_overrides["vfls_tau"]
        elif vfls_mode.startswith("v5b_"):
            v_params["v5b_tau"] = name_overrides["vfls_tau"]

    if vfls_mode and "vfls_scale_up_factor" in name_overrides:
        if vfls_mode.startswith("v2legacy_"):
            v_params["v2legacy_scale_up_factor"] = name_overrides["vfls_scale_up_factor"]
        elif vfls_mode.startswith("v1_"):
            v_params["v1_scale_up_factor"] = name_overrides["vfls_scale_up_factor"]
        elif vfls_mode.startswith("v2_"):
            v_params["v2_scale_up_factor"] = name_overrides["vfls_scale_up_factor"]

    if vfls_mode and "vfls_scale_down_factor" in name_overrides:
        if vfls_mode.startswith("v2legacy_"):
            v_params["v2legacy_scale_down_factor"] = name_overrides["vfls_scale_down_factor"]
        elif vfls_mode.startswith("v1_"):
            v_params["v1_scale_down_factor"] = name_overrides["vfls_scale_down_factor"]
        elif vfls_mode.startswith("v2_"):
            v_params["v2_scale_down_factor"] = name_overrides["vfls_scale_down_factor"]
    
    if vfls_mode:
        if vfls_mode.startswith("v2legacy_"):
            vfls_active = VFLSV2LegacyController(
                tau=v_params.get("v2legacy_tau", v_params.get("v2_tau", v_params.get("vfls_tau", 0.8))),
                T_max=v_params.get("v2legacy_t_max", v_params.get("v2_t_max", v_params.get("vfls_t_max", 2.0))),
                ema_decay=v_params.get("v2legacy_ema_decay", v_params.get("v2_ema_decay", v_params.get("vfls_ema_decay", 0.95))),
                k=v_params.get("v2legacy_k", v_params.get("v2_k", v_params.get("vfls_k", 5))),
                cooldown=v_params.get("v2legacy_cooldown", v_params.get("vfls_cooldown", 20)),
                scale_up_factor=v_params.get("v2legacy_scale_up_factor", v_params.get("v2_scale_up_factor", 1.3)),
                scale_down_factor=v_params.get("v2legacy_scale_down_factor", v_params.get("v2_scale_down_factor", 0.995)),
                signal_clip=v_params.get("v2legacy_signal_clip", v_params.get("v2_signal_clip", 3.0)),
            )
            v2legacy_force_n_critic = v_params.get("v2legacy_n_critic", cfg.get("wgan_n_critic", None))
        elif vfls_mode.startswith("v2_"):
            vfls_active = VFLSV2Controller(
                tau=v_params.get("v2_tau", v_params.get("vfls_tau", 0.8)),
                T_max=v_params.get("v2_t_max", v_params.get("vfls_t_max", 2.0)),
                ema_decay=v_params.get("v2_ema_decay", v_params.get("vfls_ema_decay", 0.95)),
                k=v_params.get("v2_k", v_params.get("vfls_k", 5)),
                scale_up_factor=v_params.get("v2_scale_up_factor", 1.3),
                scale_down_factor=v_params.get("v2_scale_down_factor", 0.995),
                signal_clip=v_params.get("v2_signal_clip", 3.0),
            )
        elif vfls_mode.startswith("v1_"):
            vfls_active = VFLSV1Controller(
                tau=v_params.get("v1_tau", v_params.get("vfls_tau", 0.8)),
                T_max=v_params.get("v1_t_max", v_params.get("vfls_t_max", 2.0)),
                ema_decay=v_params.get("v1_ema_decay", v_params.get("vfls_ema_decay", 0.95)),
                k=v_params.get("v1_k", v_params.get("vfls_k", 5)),
                cooldown=v_params.get("v1_cooldown", v_params.get("vfls_cooldown", 20)),
                scale_up_factor=v_params.get("v1_scale_up_factor", v_params.get("vfls_scale_up_factor", 1.3)),
                scale_down_factor=v_params.get("v1_scale_down_factor", v_params.get("vfls_scale_down_factor", 0.995)),
                baseline_steps=v_params.get("v1_baseline_steps", 50),
                safe_zone=v_params.get("v1_safe_zone", 1.2),
                d_loss_ema_decay=v_params.get("v1_d_loss_ema_decay", 0.95),
                emergency_ratio=v_params.get("v1_emergency_ratio", v_params.get("vfls_emergency_ratio", 0.3)),
            )
        elif vfls_mode.startswith("v5a_"):
            vfls_active = VFLSV5AController(
                tau=v_params.get("v5a_tau", v_params.get("vfls_tau", 0.01)),
                T_max=v_params.get("v5a_t_max", v_params.get("vfls_t_max", 2.0)),
                ema_decay_fast=v_params.get("v5a_ema_decay_fast", v_params.get("vfls_ema_decay", 0.95)),
                ema_decay_slow=v_params.get("v5a_ema_decay_slow", 0.99),
                k=v_params.get("v5a_k", v_params.get("vfls_k", 5)),
                scale_up_factor=v_params.get("v5a_scale_up_factor", 1.3),
                scale_down_factor=v_params.get("v5a_scale_down_factor", 0.995),
                emergency_ratio=v_params.get("v5a_emergency_ratio", v_params.get("vfls_emergency_ratio", 0.3)),
            )
        elif vfls_mode.startswith("v5b_"):
            vfls_active = VFLSV5BController(
                tau=v_params.get("v5b_tau", v_params.get("vfls_tau", 0.35)),
                T_max=v_params.get("v5b_t_max", v_params.get("vfls_t_max", 2.0)),
                ema_decay=v_params.get("v5b_ema_decay", v_params.get("vfls_ema_decay", 0.95)),
                k=v_params.get("v5b_k", v_params.get("vfls_k", 5)),
                scale_up_factor=v_params.get("v5b_scale_up_factor", 1.3),
                scale_down_factor=v_params.get("v5b_scale_down_factor", 0.995),
                emergency_ratio=v_params.get("v5b_emergency_ratio", v_params.get("vfls_emergency_ratio", 0.3)),
            )
        else:
            vfls_active = VFLSController(
                tau=v_params.get("vfls_tau", 0.2),
                T_max=v_params.get("vfls_t_max", 2.0),
                ema_decay=v_params.get("vfls_ema_decay", 0.95),
                k=v_params.get("vfls_k", 5),
                emergency_ratio=v_params.get("vfls_emergency_ratio", 0.3),
            )

    n_critic = int(cfg.get("n_critic", 1))
    if v2legacy_force_n_critic is not None:
        n_critic = int(v2legacy_force_n_critic)

    fixed_z = torch.randn(64, zdim, 1, 1, device=device)

    g_last = 0.0
    d_last = 0.0
    training_steps = []
    global_step = 0
    trained_epochs = 0

    early_cfg = cfg.get("early_stop", {})
    early_stop_enabled = bool(early_cfg.get("enabled", False))
    early_stop_min_epoch = int(early_cfg.get("min_epoch", 8))
    early_stop_min_epoch_steps = int(early_cfg.get("min_epoch_steps", 100))
    early_stop_d_zero_threshold = float(early_cfg.get("d_loss_zero_threshold", 0.01))
    early_stop_d_low_threshold = float(early_cfg.get("d_loss_low_threshold", 0.03))
    early_stop_t_high_threshold = float(early_cfg.get("t_high_threshold", 1.95))
    early_stop_zero_d_ratio_stop = float(early_cfg.get("zero_d_ratio_stop", 0.6))
    early_stop_low_d_ratio_stop = float(early_cfg.get("low_d_ratio_stop", 0.85))
    early_stop_high_t_ratio_stop = float(early_cfg.get("high_t_ratio_stop", 0.85))

    early_stop_triggered = False
    early_stop_reason = None
    early_stop_epoch = None
    early_stop_global_step = None
    early_stop_epoch_stats = []

    print(f"[train] model={model_name} dataset={dataset_name} "
          f"seed={seed} epochs={cfg['epochs']} device={device}")

    prev_T = 1.0

    # ---- Training Loop ----
    for epoch in range(cfg["epochs"]):
        vfls_active_now = None
        if vfls_mode in ["fixed", "v1_fixed", "v2_fixed", "v2legacy_fixed", "v4_fixed",
                         "v5a_fixed", "v5b_fixed"]:
            vfls_active_now = vfls_active

        epoch_total_steps = 0
        epoch_d_zero_steps = 0
        epoch_d_low_steps = 0
        epoch_t_high_steps = 0

        for step_i, (real, _) in enumerate(loader):
            real = real.to(device)
            bs = real.size(0)

            last_real_logits = None

            # D step
            for _ in range(n_critic):
                opt_D.zero_grad()
                z = torch.randn(bs, zdim, 1, 1, device=device)
                fake = G(z).detach()
                d_real = D(real)
                d_fake = D(fake)

                if adv_loss_type == "hinge":
                    d_loss = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
                else:
                    y_real = torch.full((bs,), real_lbl, device=device)
                    y_fake = torch.full((bs,), fake_lbl, device=device)
                    d_loss = bce(d_real, y_real) + bce(d_fake, y_fake)

                d_loss.backward()
                opt_D.step()

                # Use the last D-step real logits for VFLS controller input.
                with torch.no_grad():
                    last_real_logits = d_real.detach()

            # G step
            opt_G.zero_grad()
            z = torch.randn(bs, zdim, 1, 1, device=device)
            fake = G(z)
            d_fake_g = D(fake)

            if vfls_active_now is not None:
                T, s_t, r_ema = vfls_active_now.step(
                    d_fake_g.detach(),
                    last_real_logits,
                    d_loss=float(d_loss.item())
                )

                if adv_loss_type == "hinge":
                    logits_scaled = vfls_active_now.scale(d_fake_g)
                    g_loss = -logits_scaled.mean()
                else:
                    target_real = torch.full((bs,), 1.0, device=device)
                    if hasattr(vfls_active_now, "generator_loss"):
                        g_loss = vfls_active_now.generator_loss(d_fake_g, target_real)
                    else:
                        logits_scaled = vfls_active_now.scale(d_fake_g)
                        g_loss = bce(logits_scaled, target_real)
            else:
                if adv_loss_type == "hinge":
                    g_loss = -d_fake_g.mean()
                else:
                    g_loss = bce(d_fake_g, torch.full((bs,), 1.0, device=device))

            g_loss.backward()
            opt_G.step()

            g_last = float(g_loss.item())
            d_last = float(d_loss.item())
            global_step += 1
            epoch_total_steps += 1

            # Get current T and S for logging
            T_log = 1.0
            s_ema_log = 0.0
            deficit_log = 0.0
            brake_active_log = False
            
            if vfls_active_now is not None:
                T_log = vfls_active_now.T
                brake_active_log = bool(
                    getattr(vfls_active_now, "_last_brake_triggered", False)
                )
                if isinstance(vfls_active_now, (VFLSV5AController, VFLSV5BController)):
                    # V5A: Deficit = delta_s_fake, V5B: Deficit = ratio
                    s_ema_log = vfls_active_now._s_fake_ema or 0.0
                    deficit_log = float(getattr(vfls_active_now, "_last_signal", 0.0))
                elif hasattr(vfls_active_now, "_s_fake_ema") and hasattr(vfls_active_now, "_s_real_ema"):
                    s_ema_log = vfls_active_now._s_fake_ema or 0.0
                    deficit_log = max(
                        0.0,
                        (vfls_active_now._s_real_ema or 0.0) - (vfls_active_now._s_fake_ema or 0.0),
                    )
                elif hasattr(vfls_active_now, "_s_ema"):
                    s_ema_log = vfls_active_now._s_ema or 0.0
                    # For V2 logs, Deficit column stores s_norm proxy.
                    deficit_log = float(getattr(vfls_active_now, "_last_s_norm", 0.0))

            with torch.no_grad():
                d_fake_mean_log = float(torch.sigmoid(d_fake_g.detach()).mean().item())
                s_fake_log = math.log1p(max(float(d_fake_g.detach().var().item()), 0.0))
                if last_real_logits is not None:
                    s_real_log = math.log1p(max(float(last_real_logits.var().item()), 0.0))
                else:
                    s_real_log = 0.0

            if T_log > prev_T + 1e-12:
                t_direction = "up"
            elif T_log < prev_T - 1e-12:
                t_direction = "down"
            else:
                t_direction = "hold"

            if d_last <= early_stop_d_zero_threshold:
                epoch_d_zero_steps += 1
            if d_last <= early_stop_d_low_threshold:
                epoch_d_low_steps += 1
            if T_log >= early_stop_t_high_threshold:
                epoch_t_high_steps += 1

            training_steps.append({
                "epoch": epoch,
                "step": step_i,
                "global_step": global_step,
                "loss_D": round(d_last, 6),
                "loss_G": round(g_last, 6),
                "T": round(T_log, 6),
                "S_ema": round(s_ema_log, 6),
                "Deficit": round(deficit_log, 6),
                "T_active": T_log > 1.0,
                "T_direction": t_direction,
                "d_fake_mean": round(d_fake_mean_log, 6),
                "s_real": round(s_real_log, 6),
                "s_fake": round(s_fake_log, 6),
                "brake_active": brake_active_log,
            })

            prev_T = T_log

            if step_i % 200 == 0:
                print(f"  Epoch [{epoch + 1}/{cfg['epochs']}] "
                      f"Step [{step_i}/{len(loader)}] "
                      f"D={d_last:.4f} G={g_last:.4f} T={T_log:.4f}")

        trained_epochs = epoch + 1

        if early_stop_enabled and epoch_total_steps >= early_stop_min_epoch_steps:
            current_epoch = epoch + 1
            gate_epoch = current_epoch >= early_stop_min_epoch

            zero_d_ratio = epoch_d_zero_steps / max(1, epoch_total_steps)
            low_d_ratio = epoch_d_low_steps / max(1, epoch_total_steps)
            high_t_ratio = epoch_t_high_steps / max(1, epoch_total_steps)

            early_stop_epoch_stats.append({
                "epoch": current_epoch,
                "steps": epoch_total_steps,
                "zero_d_ratio": round(zero_d_ratio, 6),
                "low_d_ratio": round(low_d_ratio, 6),
                "high_t_ratio": round(high_t_ratio, 6),
            })

            hard_fail = (
                zero_d_ratio >= early_stop_zero_d_ratio_stop
                and high_t_ratio >= early_stop_high_t_ratio_stop
            )
            soft_fail = (
                low_d_ratio >= early_stop_low_d_ratio_stop
                and high_t_ratio >= early_stop_high_t_ratio_stop
            )

            if gate_epoch and (hard_fail or soft_fail):
                early_stop_triggered = True
                early_stop_reason = (
                    "hard_fail_zero_d_and_high_t" if hard_fail else "soft_fail_low_d_and_high_t"
                )
                early_stop_epoch = current_epoch
                early_stop_global_step = global_step
                print(
                    "[early-stop] "
                    f"epoch={current_epoch} reason={early_stop_reason} "
                    f"zero_d_ratio={zero_d_ratio:.3f} "
                    f"low_d_ratio={low_d_ratio:.3f} high_t_ratio={high_t_ratio:.3f}"
                )
                break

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

    if training_steps:
        t_values = [float(s.get("T", 1.0)) for s in training_steps]
        t_directions = [s.get("T_direction", "hold") for s in training_steps]

        non_hold_dirs = [d for d in t_directions if d in ("up", "down")]
        t_direction_changes = 0
        last_dir = None
        for d in non_hold_dirs:
            if last_dir is None:
                last_dir = d
                continue
            if d != last_dir:
                t_direction_changes += 1
                last_dir = d

        brake_trigger_count = sum(1 for s in training_steps if s.get("brake_active", False))

        t_stats = {
            "t_gt1_ratio": sum(1 for t in t_values if t > 1.0) / len(t_values),
            "t_gt1_5_ratio": sum(1 for t in t_values if t > 1.5) / len(t_values),
            "t_mean": sum(t_values) / len(t_values),
            "t_max": max(t_values),
            "t_direction_changes": t_direction_changes,
            "brake_trigger_count": brake_trigger_count,
        }
    else:
        t_stats = {
            "t_gt1_ratio": 0.0,
            "t_gt1_5_ratio": 0.0,
            "t_mean": 1.0,
            "t_max": 1.0,
            "t_direction_changes": 0,
            "brake_trigger_count": 0,
        }

    # ---- Save run log ----
    run_log = {
        "dataset": dataset_name,
        "model": model_name,
        "base_model": base_model,
        "vfls_mode": vfls_mode,
        "adversarial_loss": adv_loss_type,
        "experimental_combo": False,
        "seed": seed,
        "epochs": cfg["epochs"],
        "trained_epochs": trained_epochs,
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
        "t_stats": t_stats,
        "early_stop": {
            "enabled": early_stop_enabled,
            "triggered": early_stop_triggered,
            "reason": early_stop_reason,
            "stop_epoch": early_stop_epoch,
            "stop_global_step": early_stop_global_step,
            "criteria": {
                "min_epoch": early_stop_min_epoch,
                "min_epoch_steps": early_stop_min_epoch_steps,
                "d_loss_zero_threshold": early_stop_d_zero_threshold,
                "d_loss_low_threshold": early_stop_d_low_threshold,
                "t_high_threshold": early_stop_t_high_threshold,
                "zero_d_ratio_stop": early_stop_zero_d_ratio_stop,
                "low_d_ratio_stop": early_stop_low_d_ratio_stop,
                "high_t_ratio_stop": early_stop_high_t_ratio_stop,
            },
            "epoch_stats": early_stop_epoch_stats,
        },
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
