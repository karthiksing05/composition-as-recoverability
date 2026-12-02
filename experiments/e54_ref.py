"""E54 stage 0/1: batches, the reference systems R0 / R1 / R2 (PLAN_R11 "Reference systems").
All three share h = sum_role R_role sum_slot a(role, slot) e(slot), d = 128, e in R^32 (frozen, e54_encoder / whitened one-hot for L).
  R0 oracle    a = true role slots, e = clean code of the true part (ceiling; perception excluded).
  R1 constructed  fixed orthogonal R (QR of a random 128x128, columns split in blocks of 32), role assigner = 2-layer transformer over
               the content-MASKED slot features (L: statement tokens with attribute words -> SP; S: box coordinates, scale, visible
               fraction; T: frame index), trained by cross-entropy on the true role slots, hard argmax at test.
  R2 learned   same frozen e; 4-layer transformer -> soft role weights over slots (softmax over slots, per role); R_role learned;
               trained end to end with the answer loss (MSE of R_role^T h against the true part code), same steps / data as R1.
Answer = R_role^T h; L: argmax inside each attribute block (exact match of 4 words); S/T: nearest of 4 candidate glyphs in e-space.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import e54_data as D

DH = 128
DE = D.DE


# ---------------------------------------------------------------- batches
def _t(x, dev, dt=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dt, device=dev)


@torch.no_grad()
def build(ctx, raw, pool=None, rng=None):
    """raw generator output -> batch dict.  ctx: enc, world, dev.  pool: part array the 3rd/4th candidates are drawn from."""
    dev, enc, W = ctx["dev"], ctx["enc"], ctx["world"]
    n, fmt = raw["n"], raw["fmt"]
    b = dict(n=n, fmt=fmt, fig=_t(raw["fig"], dev, torch.long), gnd=_t(raw["gnd"], dev, torch.long))
    if fmt == "L":
        cf, cg = D.code_attr(raw["fvals"]), D.code_attr(raw["gvals"])
        c1, c2 = D.code_attr(raw["first"]), D.code_attr(raw["second"])
        b.update(E=_t(np.stack([c1, c2], 1), dev), Tfig=_t(cf, dev), Tgnd=_t(cg, dev), Pfig=_t(cf, dev), Pgnd=_t(cg, dev),
                 Pfirst=_t(c1, dev), Psecond=_t(c2, dev), tokm=_t(raw["tokm"], dev, torch.long), span=_t(raw["span"], dev),
                 fvals=_t(raw["fvals"], dev, torch.long), gvals=_t(raw["gvals"], dev, torch.long),
                 phr=raw["phr"], held=raw["held"], tmpl=raw["tmpl"], variant=np.full(n, "L"))
        return b
    zf, zg = raw["zf"], raw["zg"]
    gimg = lambda z: _t(W.glyph(z), dev)
    clean = lambda z: enc(gimg(z))
    if fmt == "S":
        E = enc(_t(raw["crops"], dev).reshape(-1, 8, 8), _t(raw["cmask"], dev).reshape(-1, 8, 8)).reshape(n, 3, DE)
        fl = raw["figleft"][:, None]
        p1 = np.where(fl, zf, zg); p2 = np.where(fl, zg, zf)
        b.update(feat=_t(raw["feat"], dev), variant=np.full(n, raw["variant"]), figleft=raw["figleft"])
        extra = [raw["zd"]]
    else:
        E = enc(_t(raw["events"], dev).reshape(-1, 8, 8)).reshape(n, 2, DE)
        p1, p2 = zf, zg   # position = meaning for T (figure is the earlier event)
        b.update(feat=_t(raw["feat"], dev), variant=np.full(n, "T"))
        extra = []
    rng = rng or np.random.default_rng(0)
    # candidates: figure, ground, (S: distractor), random pool parts distinct from both
    need = 4 - 2 - len(extra)
    pl = zf if pool is None else pool
    cz = [zf, zg] + extra
    for _ in range(need):
        c = pl[rng.integers(0, len(pl), n)]
        for _try in range(20):
            bad = (np.abs(c - zf).sum(1) < 1e-9) | (np.abs(c - zg).sum(1) < 1e-9)
            if not bad.any():
                break
            c = np.where(bad[:, None], pl[rng.integers(0, len(pl), n)], c)
        cz.append(c)
    cz = np.stack(cz, 1)                                                   # (n, 4, 8)  [fig, gnd, ...]
    perm = np.stack([rng.permutation(4) for _ in range(n)])
    czp = np.take_along_axis(cz, perm[:, :, None], 1)
    cand_fig = np.argmax(perm == 0, 1); cand_gnd = np.argmax(perm == 1, 1)
    candE = enc(gimg(czp.reshape(-1, D.Q))).reshape(n, 4, DE)
    b.update(E=E, Tfig=clean(zf), Tgnd=clean(zg), Pfig=_t(zf, dev), Pgnd=_t(zg, dev), Pfirst=_t(p1, dev), Psecond=_t(p2, dev),
             cand_E=candE, cand_fig=_t(cand_fig, dev, torch.long), cand_gnd=_t(cand_gnd, dev, torch.long),
             imfig=gimg(zf).flatten(1), imgnd=gimg(zg).flatten(1))
    return b


def make_batch(ctx, fmt, f, g, rng, variant="fixed", phr=None, held=False, pool=None):
    """f, g: part arrays (n,.) in figure / ground role.  Candidate pool (S/T) defaults to the parts of f and g."""
    pool = np.concatenate([f, g]) if pool is None else pool
    if fmt == "L":
        raw = D.gen_L(rng, f, g, phr, held)
    elif fmt == "S":
        raw = D.gen_S(rng, ctx["world"], f, g, variant)
    else:
        raw = D.gen_T(rng, ctx["world"], f, g)
    return build(ctx, raw, pool, rng)


def cat(bs):
    out = {}
    for k, v in bs[0].items():
        if isinstance(v, torch.Tensor):
            out[k] = torch.cat([b[k] for b in bs])
        elif isinstance(v, np.ndarray):
            out[k] = np.concatenate([b[k] for b in bs])
        elif k == "n":
            out[k] = sum(b["n"] for b in bs)
        else:
            out[k] = v
    return out


def sub(b, idx):
    idx_t = torch.as_tensor(idx, device=b["fig"].device) if not isinstance(idx, torch.Tensor) else idx
    idx_n = idx_t.cpu().numpy()
    out = {}
    for k, v in b.items():
        if isinstance(v, torch.Tensor):
            out[k] = v[idx_t]
        elif isinstance(v, np.ndarray):
            out[k] = v[idx_n]
        elif k == "n":
            out[k] = len(idx_n)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------- systems
class Assigner(nn.Module):
    def __init__(self, fmt, layers, d=64, rel=False):
        super().__init__()
        self.fmt, self.rel = fmt, rel
        if fmt == "L":
            self.emb = nn.Embedding(D.VOCAB, d)
            if rel:   # DIAGNOSTIC variant: no absolute positions; local context through two 1-d convolutions
                self.c1 = nn.Conv1d(d, d, 3, padding=1); self.c2 = nn.Conv1d(d, d, 5, padding=2)
            else:
                self.pos = nn.Parameter(torch.randn(D.TLEN, d) * 0.02)
        else:
            self.inp = nn.Linear(4 if fmt == "S" else 1, d)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, dropout=0.0, batch_first=True, norm_first=True), layers,
                                        enable_nested_tensor=False)
        self.out = nn.Linear(d, 2)

    def forward(self, b):
        """-> logits (n, K, 2): column 0 = figure, 1 = ground, over the K slots."""
        if self.fmt == "L":
            tk = b["tokm"]
            x = self.emb(tk)
            if self.rel:
                y = torch.relu(self.c1(x.transpose(1, 2))); x = x + self.c2(y).transpose(1, 2)
            else:
                x = x + self.pos
            h = self.tf(x, src_key_padding_mask=(tk == D.PAD))
            return torch.einsum("nst,ntr->nsr", b["span"], self.out(h))
        return self.out(self.tf(self.inp(b["feat"])))


class Sys(nn.Module):
    def __init__(self, fmt, kind, seed=0, rel=False):
        super().__init__()
        self.fmt, self.kind = fmt, kind
        torch.manual_seed(seed)
        if kind != "r0":
            self.assigner = Assigner(fmt, 4 if kind == "r2" else 2, rel=rel)
        Qm, _ = torch.linalg.qr(torch.randn(DH, DH, generator=torch.Generator().manual_seed(54_321)))
        Rfix = Qm[:, :2 * DE].reshape(DH, 2, DE).permute(1, 0, 2).contiguous()        # (2, 128, 32), orthonormal columns across roles
        if kind == "r2":
            self.R = nn.Parameter(torch.randn(2, DH, DE) / DH ** 0.5)
        else:
            self.register_buffer("R", Rfix)

    def weights(self, b):
        K = b["E"].shape[1]
        if self.kind == "r0":
            return torch.stack([F.one_hot(b["fig"], K), F.one_hot(b["gnd"], K)], 1).float()
        lg = self.assigner(b).permute(0, 2, 1)                                         # (n, 2, K)
        if self.kind == "r1":
            return F.one_hot(lg.argmax(-1), K).float()
        return lg.softmax(-1)

    def state(self, b):
        if self.kind == "r0":
            pooled = torch.stack([b["Tfig"], b["Tgnd"]], 1)
        else:
            pooled = torch.einsum("nrk,nkd->nrd", self.weights(b), b["E"])
        return torch.einsum("rcd,nrd->nc", self.R, pooled)

    def read(self, h, role):
        return h @ self.R[role]


def train(sysm, b, steps, bs=128, lr=1e-3, seed=0, log=None):
    """R1: cross-entropy of the assigner on the true role slots.  R2: end to end MSE of the two reads."""
    if hasattr(sysm, "fit"):   # frontier systems (e54_train.Frontier) carry their native procedure (optimizer, aux loss, jitter)
        return sysm.fit(b, steps, bs=bs, lr=lr, seed=seed, log=log)
    g = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.Adam([p for p in sysm.parameters() if p.requires_grad], lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = b["n"]
    for st in range(steps):
        idx = torch.randint(0, n, (bs,), generator=g).to(b["fig"].device)
        bb = sub(b, idx)
        if sysm.kind == "r1":
            lg = sysm.assigner(bb)
            loss = F.cross_entropy(lg[:, :, 0], bb["fig"]) + F.cross_entropy(lg[:, :, 1], bb["gnd"])
        else:
            h = sysm.state(bb)
            loss = ((sysm.read(h, 0) - bb["Tfig"]) ** 2).mean() + ((sysm.read(h, 1) - bb["Tgnd"]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if log and (st % 500 == 0 or st == steps - 1):
            log(f"  step {st} loss {loss.item():.4f}")
    return sysm


# ---------------------------------------------------------------- scoring
@torch.no_grad()
def correct(b, rd, role):
    """rd (n, 32) read vector for role 0/1 -> bool tensor (n,)."""
    if b["fmt"] == "L":
        pred = rd.reshape(-1, D.NA, D.NV).argmax(-1)
        return (pred == (b["fvals"] if role == 0 else b["gvals"])).all(1)
    d = ((rd[:, None, :] - b["cand_E"]) ** 2).sum(-1)
    return d.argmin(1) == (b["cand_fig"] if role == 0 else b["cand_gnd"])


@torch.no_grad()
def answers(sysm, b, h=None):
    h = sysm.state(b) if h is None else h
    return correct(b, sysm.read(h, 0), 0), correct(b, sysm.read(h, 1), 1)


def load_or_train(ctx, fmt, kind, btrain, steps, seed, tag, log=print, rel=False):
    path = os.path.join(ctx["ckdir"], f"{fmt}_{kind}{'rel' if rel else ''}_{tag}_s{seed}.pt")
    s = Sys(fmt, kind, seed, rel=rel).to(ctx["dev"])
    if os.path.exists(path):
        s.load_state_dict(torch.load(path, map_location=ctx["dev"])); log(f"  loaded {path}")
    elif kind != "r0":
        train(s, btrain, steps, seed=seed, log=log)
        os.makedirs(ctx["ckdir"], exist_ok=True); torch.save(s.state_dict(), path)
    s.eval()
    return s
