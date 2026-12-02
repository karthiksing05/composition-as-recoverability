"""E51 (registered in notes/audit/PLAN_R10.md): a learned scaffold on SCAN add-jump.
Types: base (transformer), tpr (tensor-product role binding in the encoder), aux (base + linear recovery loss).
Roles (identical for all types), by textual order in the command template:
  A1 = action word of the first clause, D1 = left/right word of the first clause,
  A2 = action word of the second clause, D2 = left/right word of the second clause.
Clauses are split at 'and' / 'after'. Action words: walk look run jump turn; direction: left right; absent = zero vector.
Primitive embeddings: fixed N(0,1) vectors of dimension Q=16 (one table for actions, one for directions).
Settings per (type, seed):
  main      jump-alone lines replaced by 20 lines with a seed token <js> -> I_JUMP (teaches the output token only);
            the real input token 'jump' is never trained. Reach: freeze all but one new embedding for 'jump',
            fit by Adam from k copies of 'jump' -> I_JUMP, score exact match on add-jump test compositions.
  standard  original add-jump training set (jump alone in training), no test-time fit.
Kappa: ridge probe of the mean-pooled final encoder state, fit on commands without 'look', evaluated on commands
with 'look' (primitive new to the probe); E2 references (concat / sum of role embeddings, random projection to the
state width) read out the same way; kappa = (model - sum) / (concat - sum)."""
import argparse, json, math, os, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import RidgeCV

D = "/coc/flash10/ksingara3/compositionality-theory/data_ext/SCAN/add_prim_split/"
ACT = ["walk", "look", "run", "jump", "turn"]; DIR = ["left", "right"]; Q = 16
IW = ["<pad>", "<js>", "walk", "look", "run", "jump", "turn", "left", "right", "opposite", "around", "twice", "thrice", "and", "after"]
OW = ["<pad>", "<bos>", "<eos>", "I_WALK", "I_LOOK", "I_RUN", "I_JUMP", "I_TURN_LEFT", "I_TURN_RIGHT"]
I2, O2 = {w: i for i, w in enumerate(IW)}, {w: i for i, w in enumerate(OW)}
JUMP = I2["jump"]; MAXO = 50


def read(f):
    out = []
    for l in open(D + f, encoding="utf-8"):
        a, b = l.strip()[4:].split(" OUT: ")
        out.append((a.split(), b.split()))
    return out


def roles(toks):
    """slot per token (0 A1, 1 D1, 2 A2, 3 D2, 4 other) and the 4 role fillers (action idx / dir idx or -1)."""
    slot, fill, c = [], [-1] * 4, 0
    for t in toks:
        if t in ("and", "after"):
            c = 1; slot.append(4)
        elif t in ACT or t == "<js>":
            fill[2 * c] = ACT.index("jump" if t == "<js>" else t); slot.append(2 * c)
        elif t in DIR:
            fill[2 * c + 1] = DIR.index(t); slot.append(2 * c + 1)
        else:
            slot.append(4)
    return slot, fill


def tables(seed):
    g = np.random.default_rng(777 + seed)
    return g.normal(size=(len(ACT), Q)), g.normal(size=(len(DIR), Q))


def targets(fill, TA, TD):
    z = np.zeros(Q)
    return np.concatenate([TA[fill[0]] if fill[0] >= 0 else z, TD[fill[1]] if fill[1] >= 0 else z,
                           TA[fill[2]] if fill[2] >= 0 else z, TD[fill[3]] if fill[3] >= 0 else z])


def encode(pairs, TA, TD):
    n = len(pairs); L = max(len(a) for a, _ in pairs)
    X = torch.zeros(n, L, dtype=torch.long); S = torch.full((n, L), 4, dtype=torch.long)
    Y = torch.zeros(n, MAXO, dtype=torch.long); T = np.zeros((n, 4 * Q), dtype=np.float32)
    for i, (a, b) in enumerate(pairs):
        X[i, :len(a)] = torch.tensor([I2[w] for w in a])
        s, f = roles(a); S[i, :len(a)] = torch.tensor(s); T[i] = targets(f, TA, TD)
        y = [O2["<bos>"]] + [O2[w] for w in b] + [O2["<eos>"]]
        Y[i, :len(y)] = torch.tensor(y)
    return X, S, Y, torch.tensor(T)


class Net(nn.Module):
    def __init__(self, kind, d=256, enc=5, dec=5, ff=1024, h=8, p=0.1):
        super().__init__()
        self.kind, self.d = kind, d
        self.df = 32 if kind == "tpr" else d
        self.emb = nn.Embedding(len(IW), self.df, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=self.df ** -0.5)
        with torch.no_grad(): self.emb.weight[0].zero_()
        self.new = nn.Parameter(torch.zeros(self.df)); self.use_new = False
        if kind == "tpr":
            self.role = nn.Embedding(5, d // self.df)  # 32 x 8 = 256
            nn.init.normal_(self.role.weight, std=(d // self.df) ** -0.5)
        self.pos = nn.Embedding(64, d); self.oemb = nn.Embedding(len(OW), d); self.opos = nn.Embedding(MAXO + 2, d)
        mk = lambda: dict(d_model=d, nhead=h, dim_feedforward=ff, dropout=p, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(**mk()), enc, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(**mk()), dec, norm=nn.LayerNorm(d))
        self.out = nn.Linear(d, len(OW))
        self.aux = nn.Linear(d, 4 * Q)

    def encode(self, X, S):
        f = self.emb(X)
        if self.use_new:
            f = torch.where((X == JUMP).unsqueeze(-1), self.new.expand_as(f), f)
        if self.kind == "tpr":
            f = (f.unsqueeze(-1) * self.role(S).unsqueeze(-2)).flatten(2)   # filler (x) role
        x = f * math.sqrt(self.d) + self.pos(torch.arange(X.shape[1], device=X.device))
        pad = X == 0
        H = self.enc(x, src_key_padding_mask=pad)
        m = (~pad).unsqueeze(-1).float()
        return H, pad, (H * m).sum(1) / m.sum(1)

    def decode(self, H, pad, Yin):
        n = Yin.shape[1]
        y = self.oemb(Yin) * math.sqrt(self.d) + self.opos(torch.arange(n, device=Yin.device))
        cm = torch.triu(torch.full((n, n), float("-inf"), device=Yin.device), 1)
        return self.out(self.dec(y, H, tgt_mask=cm, memory_key_padding_mask=pad))

    def forward(self, X, S, Yin):
        H, pad, pooled = self.encode(X, S)
        return self.decode(H, pad, Yin), pooled


@torch.no_grad()
def greedy(net, X, S, bs=500):
    net.eval(); outs = []
    for i in range(0, len(X), bs):
        x, s = X[i:i + bs].cuda(), S[i:i + bs].cuda()
        H, pad, _ = net.encode(x, s)
        y = torch.full((len(x), 1), O2["<bos>"], device="cuda")
        for _ in range(MAXO):
            nxt = net.decode(H, pad, y)[:, -1].argmax(-1, keepdim=True)
            y = torch.cat([y, nxt], 1)
            if ((y == O2["<eos>"]).any(1)).all():
                break
        outs.append(y.cpu())
    return outs


def exact(net, X, S, Y):
    ok, i = 0, 0
    for y in greedy(net, X, S):
        for r in y:
            gold = Y[i]; i += 1
            n = int((gold != 0).sum().item())  # bos..eos
            r = r.tolist(); e = r.index(O2["<eos>"]) + 1 if O2["<eos>"] in r else len(r)
            ok += int(r[:e] == gold[:n].tolist())
    return ok / len(X)


def train(kind, seed, trainpairs, TA, TD, maxep=60, bs=128, lr=5e-4, lam=1.0):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rng = random.Random(seed); idx = list(range(len(trainpairs))); rng.shuffle(idx)
    val = [trainpairs[i] for i in idx[:1000]]; tr = [trainpairs[i] for i in idx[1000:]]
    X, S, Y, T = encode(tr, TA, TD); Xv, Sv, Yv, _ = encode(val, TA, TD)
    net = Net(kind).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    steps = maxep * (len(X) // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    va = 0.0; ep = 0; used = 0
    for ep in range(1, maxep + 1):
        net.train(); perm = torch.randperm(len(X))
        for j in range(len(X) // bs):
            b = perm[j * bs:(j + 1) * bs]
            x, s, y, t = X[b].cuda(), S[b].cuda(), Y[b].cuda(), T[b].cuda()
            lg, pooled = net(x, s, y[:, :-1])
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y[:, 1:].reshape(-1), ignore_index=0)
            if kind == "aux":
                loss = loss + lam * F.mse_loss(net.aux(pooled), t)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            if used < steps - 1: sched.step(); used += 1
        if ep % 4 == 0 or ep == maxep:
            va = exact(net, Xv, Sv, Yv)
            print(f"{kind} s{seed} ep{ep} val_exact {va:.4f}", flush=True)
            if va >= 0.98 and ep >= 12:
                break
    return net, va, ep, val


def readout_r2(Hfit, Tfit, Hev, Tev):
    mu, sd = Hfit.mean(0), Hfit.std(0) + 1e-6; rs = []
    for r in range(4):
        sl = slice(r * Q, (r + 1) * Q)
        lin = RidgeCV(alphas=np.logspace(-4, 3, 15)).fit((Hfit - mu) / sd, Tfit[:, sl])
        p, t = lin.predict((Hev - mu) / sd), Tev[:, sl]
        # denominator about the FIT-set mean: eval commands all hold 'look', so their own target variance is ~0
        rs.append(float(1 - ((p - t) ** 2).sum() / ((t - Tfit[:, sl].mean(0)) ** 2).sum()))
    return float(np.mean(rs))


def kappa(net, seed, pool_pairs, TA, TD, tag="x"):
    """fit on commands with no 'look', evaluate on commands that contain 'look'."""
    nolook = [p for p in pool_pairs if "look" not in p[0]]; look = [p for p in pool_pairs if "look" in p[0]]
    r = random.Random(5); r.shuffle(nolook); r.shuffle(look)
    fit, ev = nolook[:3000], look[:1500]
    out = {}
    H, Tg = {}, {}
    net.eval()
    for nm, ps in (("fit", fit), ("ev", ev)):
        X, S, Y, T = encode(ps, TA, TD); hs = []
        with torch.no_grad():
            for i in range(0, len(X), 500):
                hs.append(net.encode(X[i:i + 500].cuda(), S[i:i + 500].cuda())[2].cpu())
        H[nm], Tg[nm] = torch.cat(hs).numpy(), T.numpy()
    os.makedirs("/coc/flash10/ksingara3/compositionality-theory/data_ext/e51_states", exist_ok=True)
    np.savez(f"/coc/flash10/ksingara3/compositionality-theory/data_ext/e51_states/{tag}.npz",
             Hfit=H["fit"], Tfit=Tg["fit"], Hev=H["ev"], Tev=Tg["ev"])
    model = readout_r2(H["fit"], Tg["fit"], H["ev"], Tg["ev"])
    g = np.random.default_rng(30_000 + seed); m = net.d
    Pc = g.normal(size=(4 * Q, m)) / np.sqrt(4 * Q); Ps = g.normal(size=(Q, m)) / np.sqrt(Q)
    sm = lambda T: sum(T[:, r * Q:(r + 1) * Q] for r in range(4))
    concat = readout_r2(Tg["fit"] @ Pc, Tg["fit"], Tg["ev"] @ Pc, Tg["ev"])
    ssum = readout_r2(sm(Tg["fit"]) @ Ps, Tg["fit"], sm(Tg["ev"]) @ Ps, Tg["ev"])
    return dict(r2_model=model, r2_concat=concat, r2_sum=ssum, kappa=(model - ssum) / (concat - ssum))


def fit_new(net, k, steps=200, lr=0.05):
    """freeze everything except one new embedding for 'jump'; fit from k copies of 'jump' -> I_JUMP."""
    net.eval()
    for p in net.parameters(): p.requires_grad_(False)
    with torch.no_grad():
        net.new.copy_(net.emb.weight[[I2[w] for w in ("walk", "look", "run", "turn", "left", "right")]].mean(0))
    net.new.requires_grad_(True); net.use_new = True
    opt = torch.optim.Adam([net.new], lr=lr)
    X = torch.full((k, 1), JUMP).cuda(); S = torch.zeros((k, 1), dtype=torch.long).cuda()
    y = torch.tensor([[O2["<bos>"], O2["I_JUMP"], O2["<eos>"]]] * k).cuda()
    for _ in range(steps):
        lg, _ = net(X, S, y[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y[:, 1:].reshape(-1), reduction="sum")
        opt.zero_grad(); loss.backward(); opt.step()
    return float(loss.item())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="results/e51"); ap.add_argument("--ntest", type=int, default=2000)
    a = ap.parse_args()
    TA, TD = tables(a.seed)
    tr_all = read("tasks_train_addprim_jump.txt"); te = read("tasks_test_addprim_jump.txt")
    r = random.Random(1); r.shuffle(te); te = te[:a.ntest]       # fixed subset, same for all runs
    Xt, St, Yt, _ = encode(te, TA, TD)
    rec = dict(kind=a.kind, seed=a.seed)
    # standard add-jump (jump alone in training)
    net, va, ep, val = train(a.kind, a.seed, tr_all, TA, TD)
    rec.update(std_id=va, std_epochs=ep, std_test=exact(net, Xt, St, Yt))
    # main: jump-alone lines replaced by 20 seed-token lines
    nj = [p for p in tr_all if "jump" not in p[0]]
    main = nj + [(["<js>"], ["I_JUMP"])] * 20
    net, va, ep, val = train(a.kind, a.seed, main, TA, TD)
    rec.update(id_exact=va, epochs=ep)
    rec.update(kappa(net, a.seed, nj, TA, TD, f"{a.kind}_s{a.seed}"))
    sd = {k: v.clone() for k, v in net.state_dict().items()}
    for k in (1, 4):
        net.load_state_dict(sd); net.use_new = False
        l = fit_new(net, k)
        rec[f"reach_k{k}"] = exact(net, Xt, St, Yt); rec[f"fitloss_k{k}"] = l
    print(json.dumps(rec))
    os.makedirs(a.out, exist_ok=True)
    json.dump(rec, open(f"{a.out}/{a.kind}_s{a.seed}.json", "w", encoding="utf-8"), indent=1)
