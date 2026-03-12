"""
tgan_ats.py – Minimal DCGAN on MNIST with Adaptive Temperature Scaling (ATS).

Training output
---------------
  Soommang_TDAN_PoC/runs_ats/epoch_<N>.png   – 8×8 grid of generated images
  Soommang_TDAN_PoC/runs_ats/fid_samples/    – 10,000 individual PNGs for FID

Windows usage
-------------
  python Soommang_TDAN_PoC\\tgan_ats.py --epochs 5
"""

import argparse
import json
import os
import math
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
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "runs_ats")


def set_seed(seed: int):
    """Fix all random seeds for reproducibility."""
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
# ATS controller
# ---------------------------------------------------------------------------

class ATSController:
    """
    Adaptive Temperature Scaling controller.

    Monitors S(t) = Var(D(G(z))).
    - If S(t) < tau for *k* consecutive steps  → reheat (increase temperature)
      after *cooldown* steps since last reheat.
    - Otherwise                                  → anneal (decrease temperature).

    Temperature is applied to discriminator logits before the generator loss:
        logit_scaled = logit / T
    """

    def __init__(
        self,
        tau: float = 0.01,
        k: int = 5,
        cooldown: int = 20,
        T_init: float = 1.0,
        T_min: float = 0.5,
        T_max: float = 2.0,
        anneal_factor: float = 0.99,
        reheat_factor: float = 1.05,
    ):
        self.tau = tau
        self.k = k
        self.cooldown = cooldown
        self.T = T_init
        self.T_min = T_min
        self.T_max = T_max
        self.anneal_factor = anneal_factor
        self.reheat_factor = reheat_factor

        self._low_count = 0          # consecutive steps with S(t) < tau
        self._steps_since_reheat = cooldown  # start ready to reheat

    def step(self, logits_fake: torch.Tensor) -> float:
        """Update temperature based on current fake logits variance."""
        with torch.no_grad():
            s = float(logits_fake.var().item())

        if s < self.tau:
            self._low_count += 1
        else:
            self._low_count = 0

        if self._low_count >= self.k and self._steps_since_reheat >= self.cooldown:
            # Reheat
            self.T = min(self.T * self.reheat_factor, self.T_max)
            self._low_count = 0
            self._steps_since_reheat = 0
        else:
            # Anneal
            self.T = max(self.T * self.anneal_factor, self.T_min)
            self._steps_since_reheat += 1

        return self.T

    def scale(self, logits: torch.Tensor) -> torch.Tensor:
        """Divide logits by current temperature (beta-style scaling)."""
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
            imgs = G(z)  # [-1, 1]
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
    mode = "BASELINE (no ATS)" if args.no_ats else "ATS"
    print(f"[tgan_ats] device={device}  epochs={args.epochs}  mode={mode}"
          f"  dataset={args.dataset}  seed={args.seed}")

    # Data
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

    # Models
    G = Generator(nz=args.nz).to(device)
    D = Discriminator().to(device)
    G.apply(_weights_init)
    D.apply(_weights_init)

    criterion = nn.BCEWithLogitsLoss()
    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    ats = (None if args.no_ats
           else ATSController(tau=args.ats_tau, k=args.ats_k,
                              cooldown=args.ats_cooldown))

    fixed_z = torch.randn(64, args.nz, 1, 1, device=device)

    real_label = 1.0
    fake_label = 0.0

    # Training log for β(t)/T(t) and S(t) tracking
    training_log = {
        "config": {k: v for k, v in vars(args).items()},
        "steps": [],
    }
    global_step = 0

    for epoch in range(1, args.epochs + 1):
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

            # ATS: update temperature, then scale logits for generator loss
            with torch.no_grad():
                s_t = float(logits_fake_G.var().item())

            if ats is not None:
                T = ats.step(logits_fake_G.detach())
                logits_scaled = ats.scale(logits_fake_G)
            else:
                T = 1.0
                logits_scaled = logits_fake_G

            loss_G = criterion(logits_scaled, label_r)
            loss_G.backward()
            opt_G.step()

            # Log every step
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
                print(
                    f"  Epoch [{epoch}/{args.epochs}]  Step [{step}/{len(loader)}]"
                    f"  D={loss_D.item():.4f}  G={loss_G.item():.4f}"
                    f"  T={T:.4f}  S(t)={s_t:.6f}"
                )

        # Save grid
        with torch.no_grad():
            grid = G(fixed_z)
        grid_path = os.path.join(args.out_dir, f"epoch_{epoch:03d}.png")
        save_image(grid, grid_path, nrow=8, normalize=True, value_range=(-1, 1))
        print(f"[tgan_ats] Grid saved → {grid_path}")

    # Export FID samples
    export_fid_samples(G, device, args.nz, fid_dir, n=args.fid_n)

    # Save training log
    log_path = os.path.join(args.out_dir, "training_log.json")
    with open(log_path, "w") as f:
        json.dump(training_log, f, indent=2)
    print(f"[tgan_ats] Training log saved → {log_path}")

    # Save model checkpoint
    ckpt_path = os.path.join(args.out_dir, "checkpoint.pt")
    torch.save({
        "G_state_dict": G.state_dict(),
        "D_state_dict": D.state_dict(),
        "config": vars(args),
    }, ckpt_path)
    print(f"[tgan_ats] Checkpoint saved → {ckpt_path}")

    print("[tgan_ats] Training complete.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train DCGAN with ATS on MNIST/FashionMNIST")
    p.add_argument("--epochs",        type=int,   default=20)
    p.add_argument("--batch_size",    type=int,   default=128)
    p.add_argument("--nz",            type=int,   default=100,  help="Latent dim")
    p.add_argument("--lr",            type=float, default=2e-4, help="Learning rate")
    p.add_argument("--fid_n",         type=int,   default=10_000, help="# samples to export")
    p.add_argument("--out_dir",       type=str,   default=DEFAULT_OUT)
    p.add_argument("--seed",          type=int,   default=42,   help="Random seed")
    p.add_argument("--dataset",       type=str,   default="mnist",
                   choices=["mnist", "fashion"],
                   help="Dataset: mnist or fashion (FashionMNIST)")
    p.add_argument("--no_ats",        action="store_true",
                   help="Disable ATS (baseline DCGAN)")
    # ATS hyper-parameters
    p.add_argument("--ats_tau",       type=float, default=0.01,
                   help="Variance threshold for ATS reheat trigger")
    p.add_argument("--ats_k",         type=int,   default=5,
                   help="Consecutive low-variance steps before reheat")
    p.add_argument("--ats_cooldown",  type=int,   default=20,
                   help="Min steps between reheats")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
