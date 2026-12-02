"""E54 stage 1f / 2: the frontier systems of PLAN_R11 (10-25M parameters) with input parity (A3) and output parity (A7).
usage: python e54_train.py --fmt L --arch llama --V 8 --scale 0.1 --seed 0 [--variants plain,ar,p] [--nconf 6] [--stage stage2]
Systems (every one receives exactly what R1/R2 receive: the frozen part code per slot plus content-free side information, and emits a
32-d vector in part-code space scored like R1/R2):
  llama  F1  decoder-only, RoPE + RMSNorm + SwiGLU, causal; the question token follows the statement
  t5     F2  encoder-decoder, T5-style (learned relative position bias, RMSNorm, gated FFN); state = encoder output; decoder = 1 query token
  mamba  F3  Mamba-2 blocks (SSD recurrence in pure PyTorch SSD form: no mamba_ssm in the chunks env; padding is skipped by dt = 0)
  vit    F4  bidirectional encoder over the slot tokens (no positions), question token = CLS
Variants: plain; a = fresh 5x wholes + code jitter + role-swap by resampling (augmentation, same pair/(template, relation) restrictions);
r = auxiliary linear recovery loss from the E43 features of the state (E51 "aux"); ar = a + r; p = copy/pointer head over the input part
codes (F1, F2); sa = slot attention bottleneck + augmentation (F4); s = slot attention alone.
Six hyperparameter configs per (architecture, variant), each trained for `--steps` x 128 (A4: >= R2's 3000 x 128); selection on the
validation new-part accuracy (P_val parts, both phrasings / scene variants) among configs with in-distribution accuracy >= 0.95.
State before the question: layer chosen on P_val (probe R^2 of figure/ground parts by meaning), token states at statement positions
(E43 features for probes: first/second part span, relation token, final token); encoder output for t5.
Resumable: results/e54/<stage>_<fmt>_<arch>_V<V>_sc<scale>_s<seed>.json blocks; checkpoints of unselected configs are deleted."""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import e54_data as D
import e54_encoder as En
import e54_ref as R
import e54_eval as Ev

ROOT = "/coc/flash10/ksingara3/compositionality-theory"
FMT_ID = dict(L=1, S=2, T=3)
NSLOT = dict(L=D.TLEN, S=3, T=2)
DEFAULT_VARIANTS = dict(llama="plain,ar,p", t5="plain,ar,p", mamba="plain", vit="plain,sa")
# (d, layers, lr, weight decay, dropout): 6 configs per architecture, 10-25M parameters (t5: encoder depth; decoder = 2 blocks)
CONFIGS = dict(
    llama=[(384, 8, 3e-4, 0, 0), (384, 8, 1e-3, 0, 0), (384, 12, 3e-4, 0, 0), (320, 12, 5e-4, 0, 0), (384, 8, 3e-4, .1, .1), (384, 10, 5e-4, 0, 0)],
    t5=[(384, 6, 3e-4, 0, 0), (384, 6, 1e-3, 0, 0), (384, 10, 3e-4, 0, 0), (320, 10, 5e-4, 0, 0), (384, 6, 3e-4, .1, .1), (384, 8, 5e-4, 0, 0)],
    mamba=[(384, 12, 3e-4, 0, 0), (384, 12, 1e-3, 0, 0), (384, 16, 3e-4, 0, 0), (384, 14, 5e-4, 0, 0), (384, 12, 3e-4, .1, .1), (384, 16, 5e-4, 0, 0)],
)
CONFIGS["vit"] = CONFIGS["llama"]


# ---------------------------------------------------------------- layers
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__(); self.w = nn.Parameter(torch.ones(d)); self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


def rope_tables(L, hd, dev):
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=dev).float() / hd))
    f = torch.outer(torch.arange(L, device=dev).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


class MHA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h; self.q = nn.Linear(d, d, bias=False); self.k = nn.Linear(d, d, bias=False); self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, xq, xkv, mask, bias=None, cs=None):
        n, Lq, d = xq.shape; Lk = xkv.shape[1]; h = self.h; hd = d // h
        q = self.q(xq).view(n, Lq, h, hd).transpose(1, 2); k = self.k(xkv).view(n, Lk, h, hd).transpose(1, 2)
        v = self.v(xkv).view(n, Lk, h, hd).transpose(1, 2)
        if cs is not None:
            q = apply_rope(q, cs[0][:Lq], cs[1][:Lq]); k = apply_rope(k, cs[0][:Lk], cs[1][:Lk])
        am = mask if bias is None else bias.masked_fill(~mask, float("-inf"))
        return self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=am).transpose(1, 2).reshape(n, Lq, d))


class SwiGLU(nn.Module):
    def __init__(self, d):
        super().__init__(); ff = int(8 * d / 3 / 64) * 64
        self.w1 = nn.Linear(d, ff, bias=False); self.w3 = nn.Linear(d, ff, bias=False); self.w2 = nn.Linear(ff, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, d, h, drop=0.0):
        super().__init__()
        self.n1 = RMSNorm(d); self.att = MHA(d, h); self.n2 = RMSNorm(d); self.mlp = SwiGLU(d); self.dr = nn.Dropout(drop)

    def forward(self, x, mask, bias=None, cs=None):
        u = self.n1(x); x = x + self.dr(self.att(u, u, mask, bias, cs))
        return x + self.dr(self.mlp(self.n2(x)))


class DecBlock(nn.Module):
    def __init__(self, d, h, drop=0.0):
        super().__init__()
        self.n1 = RMSNorm(d); self.sa = MHA(d, h); self.n2 = RMSNorm(d); self.ca = MHA(d, h); self.n3 = RMSNorm(d); self.mlp = SwiGLU(d)
        self.dr = nn.Dropout(drop)

    def forward(self, y, enc, emask):
        u = self.n1(y); y = y + self.dr(self.sa(u, u, torch.ones(len(y), 1, 1, 1, dtype=torch.bool, device=y.device)))
        y = y + self.dr(self.ca(self.n2(y), enc, emask))
        return y + self.dr(self.mlp(self.n3(y)))


class Mamba2Block(nn.Module):
    """Mamba-2 (SSD) mixer: in_proj -> (z, x, B, C, dt); depthwise causal conv on (x, B, C); per-head scalar decay A; recurrence
    s_t = exp(dt A) s_{t-1} + dt x_t B_t^T, y_t = C_t s_t + D x_t; gated RMSNorm; out_proj.  SSD dual form below (T <= 14): the same function
    as the chunked SSD kernel.  Padded positions: inputs zeroed and dt = 0, so the state is untouched."""
    def __init__(self, d, expand=2, headdim=64, N=64, K=4, drop=0.0):
        super().__init__()
        self.di = expand * d; self.P = headdim; self.H = self.di // headdim; self.N = N; self.K = K
        self.norm = RMSNorm(d); self.in_proj = nn.Linear(d, 2 * self.di + 2 * N + self.H, bias=False)
        cdim = self.di + 2 * N
        self.conv = nn.Conv1d(cdim, cdim, K, groups=cdim, padding=K - 1)
        dt = torch.exp(torch.rand(self.H) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.H).uniform_(1, 16))); self.Dp = nn.Parameter(torch.ones(self.H))
        self.gn = RMSNorm(self.di); self.out_proj = nn.Linear(self.di, d, bias=False); self.dr = nn.Dropout(drop)

    def forward(self, x, valid):
        n, T, _ = x.shape; di, N, H, P = self.di, self.N, self.H, self.P
        v = valid.to(x.dtype)[..., None]
        z, xBC, dt = torch.split(self.in_proj(self.norm(x)), [di, di + 2 * N, H], -1)
        xBC = F.silu(self.conv((xBC * v).transpose(1, 2))[..., :T].transpose(1, 2))
        xs, B, C = torch.split(xBC, [di, N, N], -1)
        dt = F.softplus(dt + self.dt_bias) * v
        A = -torch.exp(self.A_log)
        xs = xs.reshape(n, T, H, P)
        # SSD (state-space dual) form of the recurrence  s_t = exp(dt_t A) s_{t-1} + dt_t x_t B_t^T,  y_t = C_t s_t + D x_t :
        # y_t = sum_{u<=t} (C_t . B_u) exp(sum_{v=u+1..t} dt_v A) dt_u x_u + D x_t   (identical function; T <= 14 so the T x T form is cheap)
        cs = torch.cumsum(dt * A, 1)                                                   # (n, T, H)
        diff = (cs[:, :, None, :] - cs[:, None, :, :]).masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))[None, :, :, None], float("-inf"))
        M = torch.einsum("ntk,nuk->ntu", C, B)[..., None] * torch.exp(diff)           # (n, T, T, H)
        y = torch.einsum("ntuh,nuhp->nthp", M, dt[..., None] * xs) + self.Dp[None, None, :, None] * xs
        y = y.reshape(n, T, di)
        return x + self.dr(self.out_proj(self.gn(y * F.silu(z))))


class SlotAttention(nn.Module):
    """Locatello et al. slot attention: K slots compete (softmax over slots) for the K..T input tokens, 3 iterations."""
    def __init__(self, d, K, iters=3):
        super().__init__()
        self.K, self.it = K, iters; self.mu = nn.Parameter(torch.randn(K, d) * 0.5)
        self.nin = RMSNorm(d); self.ns = RMSNorm(d); self.q = nn.Linear(d, d, bias=False); self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False); self.gru = nn.GRUCell(d, d)
        self.mlp = nn.Sequential(RMSNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, valid):
        n, T, d = x.shape; u = self.nin(x); k, v = self.k(u), self.v(u)
        s = self.mu[None].expand(n, -1, -1)
        for _ in range(self.it):
            a = torch.einsum("nkd,ntd->nkt", self.q(self.ns(s)), k) / d ** 0.5
            a = a.masked_fill(~valid[:, None, :], -1e9).softmax(1)
            a = a / (a.sum(-1, keepdim=True) + 1e-8)
            upd = torch.einsum("nkt,ntd->nkd", a, v)
            s = self.gru(upd.reshape(-1, d), s.reshape(-1, d)).reshape(n, self.K, d)
            s = s + self.mlp(s)
        return s


# ---------------------------------------------------------------- the frontier system
class Frontier(nn.Module):
    kind = "fr"

    def __init__(self, fmt, arch, cfg, variant="plain", seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.fmt, self.arch, self.variant = fmt, arch, variant
        d, nl, self.lr, self.wd, drop = cfg; self.d, self.nl, self.dim = d, nl, d
        h = d // 64
        self.aug = variant in ("a", "ar", "sa"); self.aux = variant in ("r", "ar")
        self.pointer = variant == "p"; self.slot = variant in ("s", "sa")
        self.jitter = 0.1 if self.aug else 0.0
        self.T = (3 if fmt == "S" else 2) if self.slot else NSLOT[fmt]
        self.nstmt_in = NSLOT[fmt]
        self.tok = nn.Embedding(D.VOCAB, d) if fmt == "L" else None
        self.wp = nn.Linear(D.DE, d); self.wf = nn.Linear(4 if fmt == "S" else 1, d) if fmt != "L" else None
        self.qe = nn.Embedding(2, d)
        if self.slot:
            self.slotatt = SlotAttention(d, self.T)
        if arch == "t5":
            self.blocks = nn.ModuleList([Block(d, h, drop) for _ in range(nl)]); self.enc_norm = RMSNorm(d)
            self.rel = nn.Parameter(torch.zeros(h, 2 * D.TLEN + 1))
            self.dec = nn.ModuleList([DecBlock(d, h, drop) for _ in range(2)])
        elif arch == "mamba":
            self.blocks = nn.ModuleList([Mamba2Block(d, drop=drop) for _ in range(nl)])
        else:
            self.blocks = nn.ModuleList([Block(d, h, drop) for _ in range(nl)])
        self.fnorm = RMSNorm(d); self.head = nn.Linear(d, D.DE)
        if self.pointer:
            self.pq = nn.Linear(d, d, bias=False); self.pk = nn.Linear(d, d, bias=False); self.pg = nn.Linear(d, 1)
        self.fdim = 4 * d if fmt == "L" else (self.T + 1) * d
        if self.aux:
            self.auxh = nn.Linear(self.fdim, 2 * D.DE)
        self.layer = nl // 2 if arch != "t5" else nl
        self._rope = {}

    def nparams(self):
        return sum(p.numel() for p in self.parameters())

    # ---- inputs (A3): frozen part code per slot + content-free side information
    def embed(self, b):
        E = b["E"]; n = len(E)
        if self.fmt == "L":
            tk = b["tokm"]; codes = torch.einsum("nst,nsc->ntc", b["span"], E) * D.NA
            x = self.tok(tk) + self.wp(codes); valid = tk != D.PAD
        else:
            side = b["feat"]
            x = self.wp(E) + self.wf(side); codes = E; valid = torch.ones(E.shape[:2], dtype=torch.bool, device=E.device)
        if self.slot:
            x = self.slotatt(x, valid); valid = torch.ones(n, self.T, dtype=torch.bool, device=x.device); codes = torch.zeros(n, self.T, D.DE, device=x.device)
        return x, valid, codes

    # ---- stacks
    def _cs(self, L, dev):
        key = (L, str(dev))
        if key not in self._rope:
            self._rope[key] = rope_tables(L, self.d // (self.d // 64), dev)
        return self._rope[key]

    def _run(self, x, vf, lo, hi):
        """blocks lo..hi on the single stream [statement; question] (llama / vit / mamba)."""
        n, L, _ = x.shape
        if self.arch == "mamba":
            for i in range(lo, hi):
                x = self.blocks[i](x, vf)
            return x
        idx = torch.arange(L, device=x.device)
        if self.arch == "llama":
            allow = idx[None, :] <= idx[:, None]
        else:
            allow = torch.ones(L, L, dtype=torch.bool, device=x.device); allow[:L - 1, L - 1] = False      # statement never sees the question
        allow = (allow[None] & vf[:, None, :]) | torch.eye(L, dtype=torch.bool, device=x.device)[None]
        mask = allow[:, None]
        cs = self._cs(L, x.device) if self.arch == "llama" else None
        for i in range(lo, hi):
            x = self.blocks[i](x, mask, None, cs)
        return x

    def _enc(self, x, valid):
        T = x.shape[1]; idx = torch.arange(T, device=x.device)
        rel = (idx[None, :] - idx[:, None]).clamp(-D.TLEN, D.TLEN) + D.TLEN
        bias = self.rel[:, rel][None]                                                   # (1, h, T, T)
        mask = (valid[:, None, None, :] | torch.eye(T, dtype=torch.bool, device=x.device)[None, None])
        for blk in self.blocks:
            x = blk(x, mask, bias, None)
        return self.enc_norm(x)

    # ---- state before the question and read-out
    def state(self, b):
        x, valid, codes = self.embed(b); n, T, d = x.shape
        if self.arch == "t5":
            c = self._enc(x, valid)
            cols = [c, valid.to(c.dtype)[..., None]]
        else:
            xs = torch.cat([x, x], 0); q = self.qe(torch.tensor([0] * n + [1] * n, device=x.device))[:, None]
            seq = torch.cat([xs, q], 1); vf = torch.cat([valid, valid], 0); vf = torch.cat([vf, torch.ones(2 * n, 1, dtype=torch.bool, device=x.device)], 1)
            a = self._run(seq, vf, 0, self.layer)
            c = torch.cat([a[:n, :T], a[:n, T:], a[n:, T:]], 1)                         # (n, T + 2, d)
            typ = torch.cat([valid.to(c.dtype), 2 * torch.ones(n, 2, device=x.device)], 1)
            cols = [c, typ[..., None]]
            codes = torch.cat([codes, torch.zeros(n, 2, D.DE, device=x.device)], 1)
        if self.pointer:
            cols.append(codes)
        return torch.cat(cols, -1)

    def read(self, h, role):
        d, T = self.d, self.T
        c, typ = h[..., :d], h[..., d]
        n = len(h)
        if self.arch == "t5":
            enc, valid = c, typ == 1
            y = self.qe(torch.full((n,), role, device=h.device))[:, None]
            emask = valid[:, None, None, :]
            for blk in self.dec:
                y = blk(y, enc, emask)
            y = self.fnorm(y); st = enc; stv = valid; codes = h[:, :, d + 1:] if self.pointer else None
        else:
            seq = torch.cat([c[:, :T], c[:, T + role:T + role + 1]], 1)
            vf = torch.cat([typ[:, :T] == 1, torch.ones(n, 1, dtype=torch.bool, device=h.device)], 1)
            x = self.fnorm(self._run(seq, vf, self.layer, self.nl))
            y = x[:, -1:]; st = x[:, :T]; stv = vf[:, :T]; codes = h[:, :T, d + 1:] if self.pointer else None
        out = self.head(y[:, 0])
        if self.pointer:
            sc = torch.einsum("nd,ntd->nt", self.pq(y[:, 0]), self.pk(st)) / d ** 0.5
            al = sc.masked_fill(~stv, float("-inf")).softmax(-1)
            g = torch.sigmoid(self.pg(y[:, 0]))
            out = (1 - g) * out + g * torch.einsum("nt,ntc->nc", al, codes)
        return out

    def interchange(self, hb, hs, M, r):
        d = self.d
        cb, cs = hb[..., :d], hs[..., :d]
        ed = torch.cat([(cs @ M)[..., :r], (cb @ M)[..., r:]], -1) @ M.T
        sel = ((hb[..., d] == 1) & (hs[..., d] == 1))[..., None]
        return torch.cat([torch.where(sel, ed, cb), hb[..., d:]], -1)

    # ---- E43 features for probes: part spans, relation token, final token (L); slot states + their mean (S, T); at the chosen layer
    def feat_from(self, h, b):
        d, T = self.d, self.T; c = h[:, :T, :d]; typ = h[:, :T, d]
        if self.fmt == "L":
            sp = torch.einsum("nst,ntd->nsd", b["span"], c).reshape(len(c), -1)
            tk = b["tokm"]; relm = ((tk >= D.REL_CANON) & (tk < D.REL_CANON + 2 * D.N_REL)).float()
            rel = torch.einsum("nt,ntd->nd", relm / relm.sum(1, keepdim=True).clamp(min=1), c)
            last = (typ == 1).sum(1).clamp(min=1) - 1
            fin = c[torch.arange(len(c), device=c.device), last]
            return torch.cat([sp, rel, fin], 1)
        return torch.cat([c.reshape(len(c), -1), c.mean(1)], 1)

    @torch.no_grad()
    def feat(self, b):
        return self.feat_from(self.state(b), b)

    # ---- native procedure: AdamW, warmup + cosine, grad clip; aux recovery loss (r), code jitter (a)
    def fit(self, b, steps, bs=128, lr=None, seed=0, log=None):
        lr = lr or self.lr
        g = torch.Generator(device="cpu").manual_seed(seed)
        opt = torch.optim.AdamW([p for p in self.parameters() if p.requires_grad], lr, betas=(0.9, 0.95), weight_decay=self.wd)
        wu = min(200, steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(wu, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
        self.train(); n = b["n"]; dev = b["fig"].device
        for st in range(steps):
            bb = R.sub(b, torch.randint(0, n, (bs,), generator=g).to(dev))
            if self.jitter:
                bb = dict(bb); bb["E"] = bb["E"] + self.jitter * torch.randn_like(bb["E"])
            h = self.state(bb)
            loss = ((self.read(h, 0) - bb["Tfig"]) ** 2).mean() + ((self.read(h, 1) - bb["Tgnd"]) ** 2).mean()
            if self.aux:
                loss = loss + ((self.auxh(self.feat_from(h, bb)) - torch.cat([bb["Tfig"], bb["Tgnd"]], 1)) ** 2).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.parameters(), 1.0); opt.step(); sched.step()
            if log and (st % 500 == 0 or st == steps - 1):
                log(f"    step {st} loss {loss.item():.4f}")
        self.eval()
        return self


# ---------------------------------------------------------------- selection, layer choice, evaluation
def val_acc(ctx, fmt, model, rng, n=900):
    P = Ev.PA(ctx, fmt)["val"]
    ia, ib = Ev.pairs_idx(rng, len(P), len(P), n, True)
    b = Ev.wholes(ctx, fmt, rng, P[ia], P[ib], None, pool=P)
    a = Ev.acc(model, b)
    with torch.no_grad():       # tie-break (new-part accuracy is exactly 0 for every config at V = 8): read-out MSE on the new validation parts
        h = model.state(b); a["mse"] = float(((model.read(h, 0) - b["Tfig"]) ** 2).mean() + ((model.read(h, 1) - b["Tgnd"]) ** 2).mean())
    return a


def w_acc(ctx, fmt, model, rng, n=600):
    """held-out pairings of P_train parts (the W track), recorded per config for the P1 check (not used for selection)."""
    P = Ev.PA(ctx, fmt)["train"]; pr = ctx["pairs"][1]; v = []
    for gn, grp in Ev.GROUPS[fmt]:
        sel = pr[rng.integers(0, len(pr), n)]
        v.append(Ev.acc(model, Ev.wholes(ctx, fmt, rng, P[sel[:, 0]], P[sel[:, 1]], grp, pool=P))["acc"])
    return float(np.mean(v))


def id_acc(ctx, fmt, model, rng, n=600):
    P = Ev.PA(ctx, fmt)["train"]; pr = ctx["pairs"][0]; v = []
    for gn, grp in Ev.GROUPS[fmt]:
        sel = pr[rng.integers(0, len(pr), n)]
        v.append(Ev.acc(model, Ev.wholes(ctx, fmt, rng, P[sel[:, 0]], P[sel[:, 1]], grp, pool=P))["acc"])
    return float(np.mean(v))


def select_layer(ctx, fmt, model, rng):
    """layer maximising the ridge recovery R^2 (figure and ground part by meaning) on P_val wholes; probe fitted on P_train + P_probe wholes."""
    if model.arch == "t5":
        return model.nl, {}
    P = Ev.PA(ctx, fmt); pf = np.concatenate([P["train"], P["probe"]])
    def mk(pool, n):
        ia, ib = Ev.pairs_idx(rng, len(pool), len(pool), n, True)
        return Ev.wholes(ctx, fmt, rng, pool[ia], pool[ib], None, pool=pool)
    bf, bv, bs = mk(pf, 1500), mk(P["val"], 300), mk(P["val"], 300)
    cands = sorted(set(range(1, model.nl + 1, max(1, model.nl // 6))) | {model.nl})
    sc = {}
    for l in cands:
        model.layer = l
        Hf, Hv, Hs = Ev.states(model, bf), Ev.states(model, bv), Ev.states(model, bs)
        s = []
        for nm in ("Pfig", "Pgnd"):
            pr = Ev.Ridge(Hf, Hv).solve(bf[nm], bv[nm]); s.append(Ev.R2S(pr.predict(Hs), bs[nm]))
        sc[l] = float(np.mean(s))
    best = max(sc, key=sc.get); model.layer = best
    return best, sc


def full_eval(ctx, fmt, model, btrain, seed, rnd_model, log):
    rr = lambda t: np.random.default_rng(54_000_000 + seed * 1000 + FMT_ID[fmt] * 100 + t)      # the same wholes as R0 / R1 / R2
    r = {}
    r["W"] = Ev.track_W(ctx, fmt, model, rr(1)); log("W", {k: round(v["acc"], 3) for k, v in r["W"].items()})
    r["S1"] = Ev.track_S1(ctx, fmt, model, rr(2)); log("S1 k0", r["S1"])
    r["S1_adapt"] = Ev.track_S1_adapt(ctx, fmt, model, rr(7), seed=seed); log("S1 k1/k4", {k: {g: round(v["mean"], 3) for g, v in x["groups"].items()} for k, x in r["S1_adapt"].items()})
    r["S2"] = Ev.track_S2(ctx, fmt, model, rr(3)); log("S2", r["S2"]["summary"])
    if fmt == "L":
        r["S2_patch"] = Ev.track_S2_patch(ctx, fmt, model, rr(8)); log("S2 patch", r["S2_patch"])
        r["S3"] = Ev.track_S3(ctx, fmt, model, rr(4)); log("S3", {k: (round(v["role_transfer"], 3), round(v["ans"], 3)) for k, v in r["S3"].items()})
        r["S3_heldout_item"] = Ev.s3_status()
    r["S5"] = Ev.track_S5(ctx, fmt, model, rr(5), rnd_model); log("S5", {k: round(v["kappa_sem"], 3) for k, v in r["S5"].items()})
    r["S4"] = Ev.track_S4(ctx, fmt, model, btrain, rr(6)); log("S4", {m: (round(v["drop"], 3), round(v["added_after"], 3)) for m, v in r["S4"].items()})
    return r


def make_train_data(ctx, fmt, seed, scale, aug):
    rngt = np.random.default_rng(54_800 + seed * 10 + FMT_ID[fmt])                               # the data R1 / R2 train on
    base = Ev.train_wholes(ctx, fmt, rngt, int(20000 * scale))
    if not aug:
        return base
    rnga = np.random.default_rng(55_800 + seed * 10 + FMT_ID[fmt]); extra = int(4 * 20000 * scale); out = [base]; got = 0
    while got < extra:
        m = min(20000, extra - got); out.append(Ev.train_wholes(ctx, fmt, rnga, m)); got += m
    return R.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", default="L"); ap.add_argument("--arch", default="llama"); ap.add_argument("--V", type=int, default=8)
    ap.add_argument("--scale", type=float, default=0.1); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", default=None); ap.add_argument("--nconf", type=int, default=6); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--stage", default="stage2"); ap.add_argument("--prep", action="store_true", help="only pretrain the shared part encoder")
    ap.add_argument("--enc_steps", type=int, default=6000)
    a = ap.parse_args()
    dev = "cuda"
    log = lambda *s: print(time.strftime("%H:%M:%S"), *s, flush=True)
    if a.prep:   # encoder of seed s is pretrained on the V = 8 P_single set (V changes only P_train and the rng stream)
        parts = D.make_parts(8); world = D.world()
        En.train_encoder(world, parts["glyph"]["single"], dev, steps=a.enc_steps, path=f"{ROOT}/data_ext/e54/enc_s{a.seed}.pt"); log("encoder ready", a.seed)
        return
    variants = (a.variants or DEFAULT_VARIANTS[a.arch]).split(",")
    tag = f"{a.fmt}_{a.arch}_V{a.V}_sc{a.scale}_s{a.seed}"
    os.makedirs(f"{ROOT}/experiments/results/e54", exist_ok=True)
    outp = f"{ROOT}/experiments/results/e54/{a.stage}_{tag}.json"
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    save = lambda: json.dump(res, open(outp + ".tmp", "w"), indent=1, default=float) or os.replace(outp + ".tmp", outp)
    parts = D.make_parts(a.V); world = D.world()
    enc = En.train_encoder(world, parts["glyph"]["single"], dev, steps=a.enc_steps, path=f"{ROOT}/data_ext/e54/enc_s{a.seed}.pt")
    for p in enc.parameters():
        p.requires_grad_(False)
    ckdir = f"{ROOT}/data_ext/e54/fr_{a.stage}_{tag}"; os.makedirs(ckdir, exist_ok=True)
    ctx = dict(dev=dev, enc=enc, world=world, parts=parts, pairs=D.split_pairs(a.V), V=a.V, ckdir=ckdir)
    res.setdefault("meta", dict(fmt=a.fmt, arch=a.arch, V=a.V, scale=a.scale, seed=a.seed, steps=a.steps, nconf=a.nconf))
    if "perception" not in res:
        res["perception"] = En.perception(enc, world, parts["glyph"]["single"], parts["glyph"]["test"], dev); save()
    cfgs = CONFIGS[a.arch][:a.nconf]
    data = {}
    for var in variants:
        aug = var in ("a", "ar", "sa")
        if aug not in data:
            data[aug] = make_train_data(ctx, a.fmt, a.seed, a.scale, aug)
        bt = data[aug]
        fkey = f"{a.fmt}/{a.arch}_{var}"
        for ci, cfg in enumerate(cfgs):
            key = f"cfg/{var}/{ci}"; ck = f"{ckdir}/{var}_c{ci}.pt"
            if key in res or fkey in res:
                continue
            log("==", tag, var, "cfg", ci, cfg, "train n", bt["n"])
            m = Frontier(a.fmt, a.arch, cfg, var, seed=a.seed * 100 + ci).to(dev)
            t0 = time.time(); m.fit(bt, a.steps, bs=128, seed=a.seed, log=log); tt = time.time() - t0
            rv = np.random.default_rng(54_900 + a.seed)
            res[key] = dict(cfg=cfg, params=m.nparams(), id=id_acc(ctx, a.fmt, m, rv), w=w_acc(ctx, a.fmt, m, rv), val=val_acc(ctx, a.fmt, m, rv), train_s=tt)
            log(key, res[key]); torch.save(m.state_dict(), ck); save(); del m
        if fkey in res:
            continue
        key_ = lambda i: (round(res[f"cfg/{var}/{i}"]["val"]["acc"], 3), -res[f"cfg/{var}/{i}"]["val"]["mse"], i)      # registered: new-part validation accuracy; ties: read-out MSE
        ok = [key_(i) for i in range(len(cfgs)) if res[f"cfg/{var}/{i}"]["id"] >= 0.95]
        flag = "ok" if ok else "NO CONFIG REACHED ID >= 0.95 (selection among all; flagged)"
        pool = ok or [key_(i) for i in range(len(cfgs))]
        best = max(pool)[2]
        cfg = cfgs[best]; m = Frontier(a.fmt, a.arch, cfg, var, seed=a.seed * 100 + best).to(dev)
        m.load_state_dict(torch.load(f"{ckdir}/{var}_c{best}.pt", map_location=dev)); m.eval()
        for p in m.parameters():
            p.requires_grad_(True)
        rv = np.random.default_rng(54_950 + a.seed)
        L, sc = select_layer(ctx, a.fmt, m, rv)
        rnd = Frontier(a.fmt, a.arch, cfg, var, seed=777 + a.seed).to(dev).eval(); rnd.layer = L
        log("selected cfg", best, cfg, "layer", L, flag)
        r = full_eval(ctx, a.fmt, m, bt, a.seed, rnd, log)
        r["meta"] = dict(selected=best, cfg=cfg, layer=L, layer_scores=sc, selection=flag, params=m.nparams(), val=res[f"cfg/{var}/{best}"]["val"], w=res[f"cfg/{var}/{best}"]["w"],
                         id=res[f"cfg/{var}/{best}"]["id"], steps=a.steps, bs=128, s1_adapt_deviation="parts adapted in groups of 8, not one at a time")
        res[fkey] = r; save()
        for i in range(len(cfgs)):
            pth = f"{ckdir}/{var}_c{i}.pt"
            if os.path.exists(pth):
                os.remove(pth)
    log("done", outp)


if __name__ == "__main__":
    main()
