import argparse
import json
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


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_dataset(name, root, image_size):
    tf = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    if name == "mnist":
        return torchvision.datasets.MNIST(root=root, train=True, download=True,
                                          transform=T.Compose([T.Resize((image_size, image_size)), T.Grayscale(3), T.ToTensor(), T.Normalize((0.5,)*3, (0.5,)*3)]))
    if name == "fashion_mnist":
        return torchvision.datasets.FashionMNIST(root=root, train=True, download=True,
                                                 transform=T.Compose([T.Resize((image_size, image_size)), T.Grayscale(3), T.ToTensor(), T.Normalize((0.5,)*3, (0.5,)*3)]))
    if name == "cifar10":
        return torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=tf)
    if name == "svhn":
        return torchvision.datasets.SVHN(root=root, split="train", download=True, transform=tf)
    if name == "celeba":
        return torchvision.datasets.CelebA(root=root, split="train", download=True, transform=tf)
    if name == "tiny_imagenet":
        tiny_path = Path(root) / "tiny-imagenet-200" / "train"
        if not tiny_path.exists():
            raise SystemExit("tiny_imagenet requires ImageFolder at data/tiny-imagenet-200/train")
        return torchvision.datasets.ImageFolder(root=str(tiny_path), transform=tf)
    raise ValueError(f"Unsupported dataset: {name}")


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
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, ndf=64, nc=3, use_sn=False):
        super().__init__()

        def conv(i, o, k, s, p):
            layer = nn.Conv2d(i, o, k, s, p, bias=False)
            return spectral_norm(layer) if use_sn else layer

        self.net = nn.Sequential(
            conv(nc, ndf, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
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
        )

    def forward(self, x):
        return self.net(x).view(-1)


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


class TempController:
    def __init__(self, t_init=1.0, t_min=1.0, t_max=2.0, tau=0.8, k=5, cool=0.995, heat=1.25):
        self.T = t_init
        self.t_min = t_min
        self.t_max = t_max
        self.tau = tau
        self.k = k
        self.cool = cool
        self.heat = heat
        self.low_count = 0
        self.ema = None

    def step(self, logits):
        s = float(logits.var().item())
        if self.ema is None:
            self.ema = s if s > 0 else 1.0
        self.ema = 0.95 * self.ema + 0.05 * s
        s_norm = s / (self.ema + 1e-8)
        if s_norm < self.tau:
            self.low_count += 1
        else:
            self.low_count = 0
        if self.low_count >= self.k:
            self.T = min(self.T * self.heat, self.t_max)
            self.low_count = 0
        else:
            self.T = max(self.T * self.cool, self.t_min)
        return self.T


def train_one(cfg, dataset, model, seed, out_dir):
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(cfg["data_root"]).resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = get_dataset(dataset, str(data_root), cfg["image_size"])
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True,
                        num_workers=cfg["num_workers"], drop_last=True)

    G = Generator().to(device)
    use_sn = model == "sngan"
    D = Discriminator(use_sn=use_sn).to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()

    ls = cfg["label_smoothing"]
    real_lbl = ls["real"] if ls.get("enabled", False) else 1.0
    fake_lbl = ls["fake"] if ls.get("enabled", False) else 0.0

    tdan_mode = model in {"tdan_baseline", "tdan_fixed", "tdan_warmup"}
    temp_ctl = TempController(
        t_init=cfg.get("dyngan_init_temperature", 1.0),
        t_min=1.0,
        t_max=2.5,
    )

    zdim = 128
    fixed = torch.randn(64, zdim, 1, 1, device=device)

    g_last = 0.0
    d_last = 0.0

    for epoch in range(cfg["epochs"]):
        sigma_start = cfg.get("diffusion_noise_start", 0.2)
        sigma_end = cfg.get("diffusion_noise_end", 0.0)
        frac = epoch / max(1, cfg["epochs"] - 1)
        sigma = sigma_start + (sigma_end - sigma_start) * frac

        warmup = (model == "tdan_warmup" and epoch < 5)

        for real, _ in loader:
            real = real.to(device)
            bs = real.size(0)

            noise_real = real
            if model == "diffusion_gan":
                noise_real = torch.clamp(real + sigma * torch.randn_like(real), -1, 1)

            # D step
            opt_D.zero_grad()
            z = torch.randn(bs, zdim, 1, 1, device=device)
            fake = G(z).detach()
            noise_fake = fake
            if model == "diffusion_gan":
                noise_fake = torch.clamp(fake + sigma * torch.randn_like(fake), -1, 1)

            d_real = D(noise_real)
            d_fake = D(noise_fake)

            if model == "wgan_gp":
                gp = gradient_penalty(D, noise_real, noise_fake, device)
                d_loss = d_fake.mean() - d_real.mean() + cfg.get("wgan_gp_lambda", 10.0) * gp
            else:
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

            if model == "wgan_gp":
                g_loss = -d_fake_g.mean()
            else:
                y_real_g = torch.full((bs,), real_lbl, device=device)

                if tdan_mode and model != "tdan_baseline" and not warmup:
                    T = temp_ctl.step(d_fake_g.detach())
                    g_logits = d_fake_g / T
                    g_loss = bce(g_logits, y_real_g)
                elif model == "dyngan":
                    # DynGAN-like dynamic temperature adaptation
                    T = temp_ctl.step(d_fake_g.detach())
                    g_logits = d_fake_g / T
                    g_loss = bce(g_logits, y_real_g)
                elif model == "improvedteq":
                    # Improved techniques: label smoothing baseline comparison
                    g_loss = bce(d_fake_g, y_real_g)
                else:
                    g_loss = bce(d_fake_g, y_real_g)

            g_loss.backward()
            opt_G.step()

            g_last = float(g_loss.item())
            d_last = float(d_loss.item())

    with torch.no_grad():
        samples = G(fixed).cpu()
        samples = (samples + 1.0) / 2.0
        grid = make_grid(samples, nrow=8)
        rep_path = out_dir / "rep.png"
        save_image(grid, rep_path)

    run_log = {
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "epochs": cfg["epochs"],
        "label_smoothing": cfg["label_smoothing"],
        "final_d_loss": d_last,
        "final_g_loss": g_last,
        "fid": None,
    }

    with open(out_dir / "run_log.json", "w", encoding="utf-8") as f:
        json.dump(run_log, f, indent=2)


def parse_args():
    p = argparse.ArgumentParser(description="Train one run for GAN family benchmark")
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
