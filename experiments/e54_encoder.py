"""E54 stage 0: the shared glyph part encoder e (frozen for every system).  Pretrained on P_single only (4000 glyph singles).
Input: an 8x8 glyph and a visibility mask (2 channels; random occluding rectangles during pretraining so occluded crops of a
scene are readable).  Loss: reconstruct the clean glyph (decoder) + a linear head recovering the declared latent z (so the code
is linearly decodable; z of P_single only).  Output e(x) in R^32, standardised on P_single.
Perception ceiling = linear-readout R^2 of z from e and reconstruction R^2 on P_test singles (clean and occluded)."""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DE = 32


class PartEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, DE))
        self.dec = nn.Sequential(nn.Linear(DE, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 64))
        self.zhead = nn.Linear(DE, 8)
        self.register_buffer("mu", torch.zeros(DE)); self.register_buffer("sd", torch.ones(DE))

    def raw(self, x, m):
        return self.enc(torch.cat([(x * m).flatten(1), m.flatten(1)], 1))

    def forward(self, x, m=None):
        """x (n, 8, 8), m (n, 8, 8) visibility (1 = visible) -> standardised code (n, 32)."""
        m = torch.ones_like(x) if m is None else m
        return (self.raw(x, m) - self.mu) / self.sd

    def decode(self, e):
        return torch.sigmoid(self.dec(e * self.sd + self.mu)).reshape(-1, 8, 8)


def occ_mask(n, g, dev, p_occ=0.5):
    """random occluding rectangle touching a border, 4..64 pixels hidden in a fraction p_occ of the rows (others clean)."""
    m = torch.ones(n, 8, 8, device=dev)
    w = torch.randint(2, 9, (n,), generator=g, device="cpu"); h = torch.randint(2, 9, (n,), generator=g, device="cpu")
    x0 = torch.randint(0, 8, (n,), generator=g, device="cpu"); y0 = torch.randint(0, 8, (n,), generator=g, device="cpu")
    side = torch.randint(0, 4, (n,), generator=g, device="cpu")
    x0 = torch.where(side == 0, torch.zeros_like(x0), torch.where(side == 1, 8 - w, x0))
    y0 = torch.where(side == 2, torch.zeros_like(y0), torch.where(side == 3, 8 - h, y0))
    x0 = torch.minimum(x0, 8 - w); y0 = torch.minimum(y0, 8 - h)
    ar = torch.arange(8)
    inx = (ar[None] >= x0[:, None]) & (ar[None] < (x0 + w)[:, None]); iny = (ar[None] >= y0[:, None]) & (ar[None] < (y0 + h)[:, None])
    hid = (iny[:, :, None] & inx[:, None, :]).float().to(dev)
    keep = (torch.rand(n, generator=g, device="cpu") < p_occ).float().to(dev)[:, None, None]
    return 1 - hid * keep


def r2(p, t):
    return float(1 - ((p - t) ** 2).sum() / ((t - t.mean(0)) ** 2).sum())


def train_encoder(world, z_single, dev, steps=6000, bs=256, seed=0, path=None):
    if path and os.path.exists(path):
        net = PartEnc().to(dev); net.load_state_dict(torch.load(path, map_location=dev)); net.eval()
        return net
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    net = PartEnc().to(dev)
    X = torch.tensor(world.glyph(z_single), dtype=torch.float32, device=dev); Z = torch.tensor(z_single, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for st in range(steps):
        j = torch.randint(0, len(X), (bs,), device=dev)
        x, z = X[j], Z[j]
        m = occ_mask(bs, g, dev)
        code = net.raw(x, m)
        rec = torch.sigmoid(net.dec(code)).reshape(-1, 8, 8)
        loss = ((rec - x) ** 2).mean() * 64 + ((net.zhead(code) - z) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()   # mu/sd (below) only rescale the code for downstream use; the decoder sees the raw code
    with torch.no_grad():
        c = net.raw(X, torch.ones_like(X)); net.mu.copy_(c.mean(0)); net.sd.copy_(c.std(0) + 1e-6)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True); torch.save(net.state_dict(), path)
    return net


@torch.no_grad()
def perception(net, world, z_single, z_test, dev, seed=1):
    """linear readout z <- e fitted on P_single (ridge), scored on P_test; reconstruction R^2; clean and occluded."""
    g = torch.Generator().manual_seed(seed)
    def enc(z, occ):
        x = torch.tensor(world.glyph(z), dtype=torch.float32, device=dev)
        m = occ_mask(len(x), g, dev, p_occ=1.0) if occ else torch.ones_like(x)
        return x, m, net(x, m)
    xs, _, es = enc(z_single, False)
    A = torch.cat([es, torch.ones(len(es), 1, device=dev)], 1).double()
    Zs = torch.tensor(z_single, device=dev).double()
    W = torch.linalg.solve(A.T @ A + 1e-3 * torch.eye(A.shape[1], device=dev).double(), A.T @ Zs)
    out = {}
    zt = torch.tensor(z_test, device=dev).double()
    for tag, occ in (("clean", False), ("occluded", True)):
        x, m, e = enc(z_test, occ)
        pz = torch.cat([e, torch.ones(len(e), 1, device=dev)], 1).double() @ W
        rec = net.decode(e)
        # reconstruction target = the clean glyph; for the occluded case also report R^2 on the hidden pixels only
        out[tag] = dict(z_linear_r2=r2(pz, zt), recon_r2=r2(rec.flatten(1), x.flatten(1)), frac_hidden=float(1 - m.mean()))
    return out
