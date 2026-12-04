"""E67 systems: five causal next-token LMs over the WEAVE token stream, ~7M trainable parameters, tied input/output embeddings
(frozen random = primary, trained = secondary).  Common interface:
    logits, states = model.run(x, edit=None, collect=False)
x (B,T) token ids; states = [h_0 .. h_L] per-position states (h_0 = input embedding; h_i = output of layer i) when collect=True;
edit = (i, fn) replaces h_i by fn(h_i) before layer i+1 (used by DAS in e67_ue.py).
Architectures (no CUDA kernels anywhere):
  llama  pilot e66_neural_timing LM: RoPE + RMSNorm + SwiGLU blocks (e54_train.Block), causal.
  mamba  Mamba-2 blocks, pure-PyTorch SSD form (e54_train.Mamba2Block), padding masked by dt = 0.
  lstm   stacked single-layer LSTMs, RMSNorm at the output.
  mlp    window MLP over the last 15 tokens (concatenated embeddings, zeros before BOS) + residual GELU layers.
  slot   slot attention over tokens (see SlotLM): K slots per position attend causally over the prefix, next token from the slots."""
import math, os, sys
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from e54_train import Block, RMSNorm, rope_tables, Mamba2Block
from e67_data import V, PAD, TMAX


class LMBase(nn.Module):
    def __init__(s, d, train_emb):
        super().__init__()
        s.d = d
        s.emb = nn.Parameter(torch.randn(V, d) / d ** 0.5, requires_grad=bool(train_emb))   # tied in/out; frozen random if not train_emb
        s.nf = RMSNorm(d)

    def embed(s, x):
        return s.emb[x] * (s.d ** 0.5)

    def readout(s, h):
        return s.nf(h) @ s.emb.T * (s.d ** 0.25)   # pilot used d**0.5 (initial loss ~280); d**0.25 starts near ln V

    @staticmethod
    def hook(h, i, edit, store):
        if edit is not None and edit[0] == i:
            h = edit[1](h)
        if store is not None:
            store.append(h)
        return h


class LlamaLM(LMBase):
    def __init__(s, d=320, L=6, h=5, drop=0.0, train_emb=False, **kw):
        super().__init__(d, train_emb)
        s.blocks = nn.ModuleList([Block(d, h, drop) for _ in range(L)]); s.hd = d // h; s.nL = L

    def run(s, x, edit=None, collect=False):
        n, T = x.shape
        cs = rope_tables(T, s.hd, x.device)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))[None, None]
        st = [] if collect else None
        h = s.hook(s.embed(x), 0, edit, st)
        for i, b in enumerate(s.blocks):
            h = s.hook(b(h, mask, None, cs), i + 1, edit, st)
        return s.readout(h), st


class MambaLM(LMBase):
    def __init__(s, d=320, L=10, drop=0.0, train_emb=False, **kw):
        super().__init__(d, train_emb)
        s.blocks = nn.ModuleList([Mamba2Block(d, drop=drop) for _ in range(L)]); s.nL = L

    def run(s, x, edit=None, collect=False):
        valid = x != PAD
        st = [] if collect else None
        h = s.hook(s.embed(x), 0, edit, st)
        for i, b in enumerate(s.blocks):
            h = s.hook(b(h, valid), i + 1, edit, st)
        return s.readout(h), st


class LSTMLM(LMBase):
    def __init__(s, d=512, L=3, drop=0.0, train_emb=False, **kw):
        super().__init__(d, train_emb)
        s.rnn = nn.ModuleList([nn.LSTM(d, d, batch_first=True) for _ in range(L)]); s.dr = nn.Dropout(drop); s.nL = L

    def run(s, x, edit=None, collect=False):
        st = [] if collect else None
        h = s.hook(s.embed(x), 0, edit, st)
        for i, r in enumerate(s.rnn):
            h = s.hook(s.dr(r(h)[0]), i + 1, edit, st)
        return s.readout(h), st


class WindowMLP(LMBase):
    """next token from the last W=15 tokens (incl. the current one): concat of their embeddings -> GELU layer -> `extra` residual GELU
    layers (pre-RMSNorm) -> linear to d -> tied readout.  States: h_0 = embeddings, h_1 = first hidden, h_2.. = residual layers."""
    def __init__(s, d=256, H=1024, extra=3, W=15, drop=0.0, train_emb=False, **kw):
        super().__init__(d, train_emb)
        s.W = W; s.inp = nn.Linear(W * d, H); s.ls = nn.ModuleList([nn.Linear(H, H) for _ in range(extra)])
        s.ns = nn.ModuleList([RMSNorm(H) for _ in range(extra)]); s.out = nn.Linear(H, d); s.dr = nn.Dropout(drop); s.nL = 1 + extra

    def run(s, x, edit=None, collect=False):
        n, T = x.shape
        st = [] if collect else None
        e = s.hook(s.embed(x), 0, edit, st)
        ep = F.pad(e, (0, 0, s.W - 1, 0))
        win = ep.unfold(1, s.W, 1).permute(0, 1, 3, 2).reshape(n, T, s.W * s.d)       # (n, T, W*d), oldest first
        h = s.hook(s.dr(F.gelu(s.inp(win))), 1, edit, st)
        for i, (l, nm) in enumerate(zip(s.ls, s.ns)):
            h = s.hook(h + s.dr(F.gelu(l(nm(h)))), i + 2, edit, st)
        return s.readout(s.out(h)), st


class SlotBlock(nn.Module):
    """one slot-attention iteration (Locatello et al.): slots compete (softmax over slots) for the prefix tokens, GRU update + MLP."""
    def __init__(s, d):
        super().__init__()
        s.nin = RMSNorm(d); s.ns = RMSNorm(d); s.q = nn.Linear(d, d, bias=False); s.k = nn.Linear(d, d, bias=False)
        s.v = nn.Linear(d, d, bias=False); s.gru = nn.GRUCell(d, d)
        s.mlp = nn.Sequential(RMSNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(s, slots, x, causal):
        n, T, K, d = slots.shape
        u = s.nin(x); k, v = s.k(u), s.v(u)
        q = s.q(s.ns(slots))                                                       # (n,T,K,d)
        a = torch.einsum("ntkd,njd->ntkj", q, k) / d ** 0.5
        a = a.masked_fill(~causal[None, :, None, :], -1e9).softmax(2)                # compete over slots
        a = a * causal[None, :, None, :]
        a = a / (a.sum(-1, keepdim=True) + 1e-8)
        upd = torch.einsum("ntkj,njd->ntkd", a, v)
        sl = s.gru(upd.reshape(-1, d), slots.reshape(-1, d)).reshape(n, T, K, d)
        return sl + s.mlp(sl)


class SlotLM(LMBase):
    """Slot attention over tokens.  Token states x_j = embedding + learned absolute position (slot attention itself is order-free).
    At every position t, K slots (learned initial values mu) run L slot-attention iterations (own weights each) over tokens j <= t
    (causal mask), then the next token is read from the flattened slots: Linear(K*d -> d), RMSNorm, tied readout.
    States: h_0 = x (B,T,d); h_i = flattened slots after iteration i (B,T,K*d)."""
    def __init__(s, d=384, L=3, K=8, drop=0.0, train_emb=False, **kw):
        super().__init__(d, train_emb)
        s.K = K; s.pos = nn.Parameter(torch.randn(TMAX, d) * 0.5); s.mu = nn.Parameter(torch.randn(K, d) * 0.5)
        s.blocks = nn.ModuleList([SlotBlock(d) for _ in range(L)]); s.ro = nn.Linear(K * d, d, bias=False); s.nL = L

    def run(s, x, edit=None, collect=False):
        n, T = x.shape
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        st = [] if collect else None
        xe = s.hook(s.embed(x) + s.pos[:T], 0, edit, st)
        sl = s.mu[None, None].expand(n, T, -1, -1)
        for i, b in enumerate(s.blocks):
            sl = b(sl, xe, causal)
            flat = s.hook(sl.reshape(n, T, s.K * s.d), i + 1, edit, st)
            sl = flat.reshape(n, T, s.K, s.d)
        return s.readout(s.ro(sl.reshape(n, T, s.K * s.d))), st


ARCH = dict(llama=LlamaLM, mamba=MambaLM, lstm=LSTMLM, mlp=WindowMLP, slot=SlotLM)

# six configs per architecture (about 7M trainable parameters each; ties in selection go to the smaller model, then the lower index)
def _six(base, alt_shapes, lrs=(5e-4, 1e-3, 2e-4)):
    out = [dict(base, lr=lrs[0]), dict(base, lr=lrs[1]), dict(base, lr=lrs[2]), dict(base, lr=lrs[0], wd=0.1, drop=0.1)]
    out += [dict(a, lr=lrs[0]) for a in alt_shapes]
    return out

CONFIGS = dict(
    llama=_six(dict(d=320, L=6, h=5, wd=0.0, drop=0.0), [dict(d=384, L=4, h=6, wd=0.0, drop=0.0), dict(d=256, L=9, h=4, wd=0.0, drop=0.0)]),
    mamba=_six(dict(d=320, L=10, wd=0.0, drop=0.0), [dict(d=256, L=16, wd=0.0, drop=0.0), dict(d=384, L=7, wd=0.0, drop=0.0)]),
    lstm=_six(dict(d=512, L=3, wd=0.0, drop=0.0), [dict(d=640, L=2, wd=0.0, drop=0.0), dict(d=384, L=6, wd=0.0, drop=0.0)], lrs=(1e-3, 2e-3, 5e-4)),
    mlp=_six(dict(d=256, H=1024, extra=3, wd=0.0, drop=0.0), [dict(d=192, H=1024, extra=4, wd=0.0, drop=0.0), dict(d=320, H=768, extra=4, wd=0.0, drop=0.0)]),
    slot=_six(dict(d=384, L=3, K=8, wd=0.0, drop=0.0), [dict(d=320, L=4, K=10, wd=0.0, drop=0.0), dict(d=448, L=2, K=8, wd=0.0, drop=0.0)]),
)
EWC_LAMBDAS = (0.1, 10.0, 1000.0)   # Amendment 2; Fisher normalised to mean 1
REPLAY_FRACS = (0.25, 0.5)
BASE_IDS = (0, 1, 4)          # replay: 3 architecture configs x 2 shares; ewc: first 2 x 3 lambdas


def get_config(arch, regime, cid):
    """6 configs per (arch, regime): plain = the six architecture configs; ewc / replay = 3 architecture configs x 2 regime parameters."""
    if regime == "plain":
        c = dict(CONFIGS[arch][cid])
    else:
        if regime == "ewc":
            c = dict(CONFIGS[arch][BASE_IDS[cid // 3]]); c["ewc_lambda"] = EWC_LAMBDAS[cid % 3]
        elif regime == "replay":
            c = dict(CONFIGS[arch][BASE_IDS[cid // 2]]); c["replay_frac"] = REPLAY_FRACS[cid % 2]
        else:
            raise ValueError(regime)
    c["cid"] = cid
    return c


def build(arch, cfg, emb):
    a = {k: v for k, v in cfg.items() if k in ("d", "L", "h", "H", "extra", "K", "drop")}
    return ARCH[arch](train_emb=(emb == "trained"), **a)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad), sum(p.numel() for p in m.parameters())
