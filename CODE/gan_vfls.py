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
    Adaptive Temperature Scaling (VFLS) controller.

    Monitors S(t) = Var(D(G(z))), normalised by its exponential moving average
    S̄(t) to produce a scale-invariant collapse signal:

        S_norm(t) = S(t) / S̄(t)

    This makes τ architecture- and dataset-agnostic: τ = 0.8 means
    "current variance dropped to 80 % of its recent average", regardless
    of the absolute variance scale.

    Rules
    -----
    - Reheat : S_norm(t) < τ  for k consecutive steps
               AND cooldown steps have elapsed since last reheat
               → T ← min(T × r_heat, T_max)
    - Anneal : otherwise
               → T ← max(T × r_cool, T_min)

    Temperature is applied only to the generator loss:
        loss_G = BCE(D(G(z)) / T, real_label)
    """

    def __init__(
        self,
        tau: float = 0.8,
        k: int = 5,
        cooldown: int = 20,
        T_init: float = 1.0,
        T_min: float = 1.0,
        T_max: float = 2.0,
        anneal_factor: float = 0.995,
        reheat_factor: float = 1.3,
        ema_decay: float = 0.95,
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
        self._steps_since_reheat = cooldown  # start ready to reheat
        self._s_mean = None                  # exponential moving average of S(t)

    def step(self, logits_fake: torch.Tensor) -> tuple:
        """
        Update temperature based on current fake logits variance.

        Returns
        -------
        T : float   – current temperature after update
        s : float   – raw S(t) = Var(D(G(z))) for logging
        """
        with torch.no_grad():
            s = float(logits_fake.var().item())

        # Initialise EMA on first call; warm-start avoids a false reheat.
        if self._s_mean is None:
            self._s_mean = s if s > 0 else 1.0

        # Update EMA
        self._s_mean = self.ema_decay * self._s_mean + (1.0 - self.ema_decay) * s

        # Normalised variance: current relative to recent average
        s_norm = s / (self._s_mean + 1e-8)

        if s_norm < self.tau:
            self._low_count += 1
        else:
            self._low_count = 0

        if (self._low_count >= self.k
                and self._steps_since_reheat >= self.cooldown):
            # Reheat
            self.T = min(self.T * self.reheat_factor, self.T_max)
            self._low_count = 0
            self._steps_since_reheat = 0
        else:
            # Anneal
            self.T = max(self.T * self.anneal_factor, self.T_min)
            self._steps_since_reheat += 1

        return self.T, s

    def scale(self, logits: torch.Tensor) -> torch.Tensor:
        """Divide logits by current temperature (β-style scaling)."""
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
               anneal_factor=args.vfls_anneal_factor,
               reheat_factor=args.vfls_reheat_factor,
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
                T, s_t = vfls_active.step(logits_fake_G.detach())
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
                s_mean_str = (f"  S̄={vfls_active._s_mean:.4f}" if vfls_active else "")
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
    p.add_argument("--vfls_reheat_factor", type=float, default=1.3,
                   help="Reheat multiplier (T ← T × reheat_factor)")
    p.add_argument("--vfls_t_min", type=float, default=1.0,
                   help="Minimum VFLS temperature")
    p.add_argument("--vfls_anneal_factor", type=float, default=0.995,
                   help="Cooling factor per step")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
