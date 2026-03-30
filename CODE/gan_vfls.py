"""
gan_vfls.py – Minimal DCGAN on MNIST with Adaptive Temperature Scaling (VFLS).

Training output
---------------
  runs_vfls/epoch_<N>.png   – 8×8 grid of generated images
  runs_vfls/fid_samples/    – 10,000 individual PNGs for FID

Windows usage
-------------
  python gan_vfls.py --epochs 20
"""

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from PIL import Image

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "runs_vfls")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _weights_init(m):
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class Generator(nn.Module):
    def __init__(self, nz: int = 100, ngf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            # input: (nz) x 1 x 1
            nn.ConvTranspose2d(nz, ngf * 4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # -> (ngf*4) x 4 x 4
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # -> (ngf*2) x 8 x 8
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # -> (ngf) x 16 x 16
            nn.ConvTranspose2d(ngf, 1, 4, 2, 3, bias=False),
            nn.Tanh(),
            # -> 1 x 28 x 28
        )

    def forward(self, z):
        return self.net(z)


# ---------------------------------------------------------------------------
# Discriminator  (logits out – no sigmoid)
# ---------------------------------------------------------------------------

class Discriminator(nn.Module):
    def __init__(self, ndf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            # input: 1 x 28 x 28
            nn.Conv2d(1, ndf, 4, 2, 3, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # -> ndf x 16 x 16
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # -> ndf*2 x 8 x 8
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # -> ndf*4 x 4 x 4
            nn.Conv2d(ndf * 4, 1, 4, 1, 0, bias=False),
            # -> 1 x 1 x 1  (raw logit, no sigmoid)
        )

    def forward(self, x):
        return self.net(x).view(-1)


# ---------------------------------------------------------------------------
# VFLS controller
# ---------------------------------------------------------------------------

class VFLSController:
    """
    Adaptive Temperature Scaling (VFLS) V2 controller.

    Monitors S(t) = Var(D(G(z))) against a fixed baseline established during
    initial calibration. Three mechanisms maintain training stability:

    1. Asymmetric decay:
        Only decay T when s_norm is clearly in the safe zone (> safe_zone).
        Prevents T from collapsing back to T_min after every scale-up event.

    2. Absolute baseline anchor:
        Collects initial `baseline_steps` of variance samples to establish a
        fixed reference. s_norm is computed against this anchor instead of a
        self-referential EMA, enabling detection of slow discriminator drift.

    3. Emergency brake (D loss monitoring):
        Monitors D loss directly. When D loss drops to < emergency_ratio of
        its EMA, T is immediately set to T_max.
    """

    def __init__(
        self,
        tau: float = 0.8,
        k: int = 5,
        cooldown: int = 20,
        T_init: float = 1.0,
        T_min: float = 1.0,
        T_max: float = 2.0,
        scale_down_factor: float = 0.995,
        scale_up_factor: float = 1.3,
        ema_decay: float = 0.95,
        baseline_steps: int = 50,
        safe_zone_threshold: float = 1.2,
        d_loss_ema_decay: float = 0.95,
        d_loss_emergency_ratio: float = 0.3,
    ):
        self.tau = tau
        self.k = k
        self.cooldown = cooldown
        self.T = T_init
        self.T_min = T_min
        self.T_max = T_max
        self.scale_down_factor = scale_down_factor
        self.scale_up_factor = scale_up_factor
        self.ema_decay = ema_decay

        self._low_count = 0
        self._steps_since_scale_up = cooldown
        
        # Absolute baseline
        self._baseline_buffer = []
        self._baseline_n = baseline_steps
        self._s_baseline = None
        self._s_mean = None

        # Asymmetric decay threshold
        self._safe_zone = safe_zone_threshold

        # Emergency brake
        self._d_loss_ema = None
        self._d_loss_ema_decay = d_loss_ema_decay
        self._d_loss_emergency_ratio = d_loss_emergency_ratio
        self._emergency_active = False

    def step(self, logits_fake: torch.Tensor, d_loss: float = None) -> tuple:
        """
        Update temperature based on current fake logits variance and D loss.

        Returns
        -------
        T : float   – current temperature after update
        s : float   – raw S(t) = Var(D(G(z))) for logging
        """
        with torch.no_grad():
            s = float(logits_fake.var().item())

        # --- Emergency Brake (D loss monitoring) ---
        if d_loss is not None and d_loss > 0:
            if self._d_loss_ema is None:
                self._d_loss_ema = d_loss
            self._d_loss_ema = (self._d_loss_ema_decay * self._d_loss_ema 
                               + (1 - self._d_loss_ema_decay) * d_loss)

            if d_loss < self._d_loss_ema * self._d_loss_emergency_ratio:
                self.T = self.T_max
                self._emergency_active = True
                self._low_count = 0
                return self.T, s

            if self._emergency_active and d_loss > self._d_loss_ema * 0.6:
                self._emergency_active = False

        if self._emergency_active:
            return self.T, s

        # --- Absolute baseline collection ---
        if self._s_baseline is None:
            self._baseline_buffer.append(s)
            if len(self._baseline_buffer) >= self._baseline_n:
                self._s_baseline = float(np.mean(self._baseline_buffer))
                self._s_baseline = max(self._s_baseline, 1e-6)
            return self.T, s

        # Smooth current signal
        if self._s_mean is None:
            self._s_mean = s
        self._s_mean = self.ema_decay * self._s_mean + (1.0 - self.ema_decay) * s

        # Compare against FIXED baseline
        s_norm = self._s_mean / (self._s_baseline + 1e-8)

        if s_norm < self.tau:
            self._low_count += 1
        else:
            self._low_count = 0

        if (self._low_count >= self.k 
                and self._steps_since_scale_up >= self.cooldown):
            self.T = min(self.T * self.scale_up_factor, self.T_max)
            self._low_count = 0
            self._steps_since_scale_up = 0
        else:
            # Asymmetric decay: only when clearly healthy
            if s_norm > self._safe_zone:
                self.T = max(self.T * self.scale_down_factor, self.T_min)
            self._steps_since_scale_up += 1

        return self.T, s

    def scale(self, logits: torch.Tensor) -> torch.Tensor:
        """Divide logits by current temperature."""
        return logits / self.T


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def export_fid_samples(
    G: Generator,
    device: torch.device,
    nz: int,
    out_dir: str,
    n: int = 10_000,
    batch_size: int = 256,
):
    """Generate *n* images and save them as individual PNGs for FID."""
    os.makedirs(out_dir, exist_ok=True)
    G.eval()
    idx = 0
    with torch.no_grad():
        while idx < n:
            bs = min(batch_size, n - idx)
            z = torch.randn(bs, nz, 1, 1, device=device)
            imgs = G(z)            # [-1, 1]
            imgs = (imgs + 1.0) / 2.0  # [0, 1]
            imgs = imgs.cpu()
            for i in range(bs):
                arr = (imgs[i, 0].numpy() * 255).clip(0, 255).astype("uint8")
                fname = os.path.join(out_dir, f"gen_{idx:05d}.png")
                Image.fromarray(arr, mode="L").save(fname)
                idx += 1
    G.train()
    print(f"[export] Saved {n} PNGs to {out_dir}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    set_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    fid_dir = os.path.join(args.out_dir, "fid_samples")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode = "BASELINE (no VFLS)" if args.no_vfls else "VFLS"
    print(f"[gan_vfls] device={device}  epochs={args.epochs}  mode={mode}"
          f"  dataset={args.dataset}  seed={args.seed}")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    DatasetClass = (torchvision.datasets.FashionMNIST
                    if args.dataset == "fashion"
                    else torchvision.datasets.MNIST)
    dataset = DatasetClass(
        root=os.path.join(SCRIPT_DIR, "data"),
        train=True,
        download=True,
        transform=transform,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, drop_last=True)

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    G = Generator(nz=args.nz).to(device)
    D = Discriminator().to(device)
    G.apply(_weights_init)
    D.apply(_weights_init)

    criterion = nn.BCEWithLogitsLoss()
    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    vfls = (None if args.no_vfls
           else VFLSController(
                tau=args.vfls_tau,
                k=args.vfls_k,
                cooldown=args.vfls_cooldown,
                T_min=args.vfls_t_min,
                scale_down_factor=args.vfls_scale_down_factor,
                scale_up_factor=args.vfls_scale_up_factor,
                baseline_steps=args.vfls_baseline_steps,
                safe_zone_threshold=args.vfls_safe_zone,
                d_loss_emergency_ratio=args.vfls_emergency_ratio,
            ))

    fixed_z = torch.randn(64, args.nz, 1, 1, device=device)

    real_label = 1.0
    fake_label = 0.0

    # Training log
    training_log = {
        "config": {k: v for k, v in vars(args).items()},
        "steps": [],
    }
    global_step = 0

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    vfls_warmup_epochs = args.vfls_warmup_epochs
    for epoch in range(1, args.epochs + 1):
        vfls_active = None if epoch <= vfls_warmup_epochs else vfls
        for step, (real, _) in enumerate(loader):
            real = real.to(device)
            bs = real.size(0)

            # ---- Train D ----
            opt_D.zero_grad()
            label_r = torch.full((bs,), real_label, device=device)
            label_f = torch.full((bs,), fake_label, device=device)

            logits_real = D(real)
            loss_D_real = criterion(logits_real, label_r)

            z = torch.randn(bs, args.nz, 1, 1, device=device)
            fake = G(z).detach()
            logits_fake_D = D(fake)
            loss_D_fake = criterion(logits_fake_D, label_f)

            loss_D = loss_D_real + loss_D_fake
            loss_D.backward()
            opt_D.step()

            # ---- Train G ----
            opt_G.zero_grad()
            z = torch.randn(bs, args.nz, 1, 1, device=device)
            fake = G(z)
            logits_fake_G = D(fake)

            # VFLS: update temperature from logits, scale for generator loss.
            # step() returns (T, s_t) — no separate variance computation needed.
            if vfls_active is not None:
                T, s_t = vfls_active.step(logits_fake_G.detach(), d_loss=loss_D.item())
                logits_scaled = vfls_active.scale(logits_fake_G)
            else:
                T = 1.0
                s_t = float(logits_fake_G.var().item())
                logits_scaled = logits_fake_G

            loss_G = criterion(logits_scaled, label_r)
            loss_G.backward()
            opt_G.step()

            global_step += 1
            training_log["steps"].append({
                "epoch": epoch,
                "step": step,
                "global_step": global_step,
                "loss_D": round(loss_D.item(), 6),
                "loss_G": round(loss_G.item(), 6),
                "T": round(T, 6),
                "S_t": round(s_t, 6),
            })

            if step % 200 == 0:
                if vfls_active and vfls_active._s_mean is not None:
                    s_mean_str = f"  S̄={vfls_active._s_mean:.4f}"
                else:
                    s_mean_str = ""
                print(
                    f"  Epoch [{epoch}/{args.epochs}]  Step [{step}/{len(loader)}]"
                    f"  D={loss_D.item():.4f}  G={loss_G.item():.4f}"
                    f"  T={T:.4f}  S(t)={s_t:.6f}{s_mean_str}"
                )

        # Save grid
        with torch.no_grad():
            grid = G(fixed_z)
        grid_path = os.path.join(args.out_dir, f"epoch_{epoch:03d}.png")
        save_image(grid, grid_path, nrow=8, normalize=True, value_range=(-1, 1))
        print(f"[gan_vfls] Grid saved → {grid_path}")

    # ------------------------------------------------------------------
    # Post-training exports
    # ------------------------------------------------------------------
    export_fid_samples(G, device, args.nz, fid_dir, n=args.fid_n)

    log_path = os.path.join(args.out_dir, "training_log.json")
    with open(log_path, "w") as f:
        json.dump(training_log, f, indent=2)
    print(f"[gan_vfls] Training log saved → {log_path}")

    ckpt_path = os.path.join(args.out_dir, "checkpoint.pt")
    torch.save({
        "G_state_dict": G.state_dict(),
        "D_state_dict": D.state_dict(),
        "config": vars(args),
    }, ckpt_path)
    print(f"[gan_vfls] Checkpoint saved → {ckpt_path}")
    print("[gan_vfls] Training complete.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Train DCGAN with VFLS on MNIST/FashionMNIST")
    p.add_argument("--epochs",       type=int,   default=20)
    p.add_argument("--batch_size",   type=int,   default=128)
    p.add_argument("--nz",           type=int,   default=100,
                   help="Latent dimension")
    p.add_argument("--lr",           type=float, default=2e-4,
                   help="Learning rate")
    p.add_argument("--fid_n",        type=int,   default=10_000,
                   help="Number of samples to export for FID")
    p.add_argument("--out_dir",      type=str,   default=DEFAULT_OUT)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--dataset",      type=str,   default="mnist",
                   choices=["mnist", "fashion"])
    p.add_argument("--no_vfls",       action="store_true",
                   help="Disable VFLS (baseline DCGAN)")
    p.add_argument("--vfls_warmup_epochs", type=int, default=0,
                   help="Number of initial epochs to run without VFLS")

    # VFLS hyperparameters
    p.add_argument("--vfls_tau",          type=float, default=0.8,
                   help=(
                       "Normalised variance threshold for reheat trigger. "
                       "τ = S(t)/S̄(t): current variance relative to its EMA. "
                       "0.8 means 'trigger if variance drops below 80%% of recent average'. "
                       "Recommended range: 0.5–0.95."
                   ))
    p.add_argument("--vfls_k",            type=int,   default=5,
                   help="Consecutive low-variance steps before reheat")
    p.add_argument("--vfls_cooldown",     type=int,   default=20,
                   help="Minimum steps between reheating events")
    p.add_argument("--vfls_scale_up_factor", type=float, default=1.3,
                   help="Reheat multiplier (T ← T × scale_up_factor)")
    p.add_argument("--vfls_t_min", type=float, default=1.0,
                   help="Minimum VFLS temperature")
    p.add_argument("--vfls_scale_down_factor", type=float, default=0.995,
                   help="Cooling factor per step")
    p.add_argument("--vfls_baseline_steps", type=int, default=50,
                   help="Steps to collect initial variance baseline")
    p.add_argument("--vfls_safe_zone", type=float, default=1.2,
                   help="S_norm threshold above which T can decay")
    p.add_argument("--vfls_emergency_ratio", type=float, default=0.3,
                   help="D loss drop ratio to trigger emergency T_max")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
