"""E46 (PLAN_R9 section E46): does recoverability kappa predict test-time reach at a matched benchmark score?

Glyph networks, V = 8 training glyphs, e2/e44 data (E.train_model: same world, vocabulary, splits and probe pools per seed).
Network types (name = <enc>_m<m>):
  slot_m64   role-filler (two role slots, shared glyph decoder)
  mlp_m64, cnn_m64   end-to-end encoders
  mlp_m8, mlp_m16, mlp_m32   width cap
  asym_m64   state e(left half) + 0.5 e(right half), one shared glyph encoder e (MLP) on the two 8x8 halves of the canvas
  blend_m64  state e(left half) + e(right half)
Each network trains (4000 steps, then 16000 if the benchmark is missed) and is gated on the benchmark:
own decoder R^2 on the withheld pairings of the 8 training glyphs (mean over input x output relation).
Measured: benchmark R^2, kappa of the e2 pool probe (rin = 1, fresh parts; references of e2_refs at the same m).
Test-time effects, encoder frozen, readers fitted outside the network:
  T1 few-shot: ridge reader on the states of the 56 ordered pairs of the training glyphs plus k wholes (new glyph in role 1,
     partners from the training glyphs) predicts the new glyph (role 1) in wholes with 16 fresh partners.  Pooled R^2 of the new
     glyph's pixels over 8 new glyphs and both input relations.  k = 1, 4, 16.
  T2 additions (e15 'write' procedure, 32 glyphs added in sequence by stored role-1 codes): old = heldout pairs, image pass
     (as e15); old_written = the same pairs built from stored codes; added = mean(role1, role2, newnew) built from codes.
  T3 one-role edit (e21 'write'): min-norm change to the state that makes the role-1 code readout return the donor's code,
     decode BESIDE, R^2 against render(donor, b).
  T4 new glyph in a new role: reader of T1 with k = 16 (new glyph seen only in role 1), scored on the new glyph in role 2.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge, RidgeCV
import e2_glyph as E
import e2_refs

K = 16
N_NEW = 32
TYPES = ["slot_m64", "mlp_m64", "cnn_m64", "mlp_m8", "mlp_m16", "mlp_m32", "asym_m64", "blend_m64"]
ATTEMPTS = (4000, 16000)
GATE = 0.9


class SumModel(nn.Module):
    """State e(left half) + c * e(right half) with one shared glyph encoder e; decoder as the generic networks."""

    def __init__(self, m, c, w=256):
        super().__init__()
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(64, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, m))
        self.dec = E.MLPDec(m)
        self.c = c

    def encode(self, x):
        return self.enc(x[:, :, :8]) + self.c * self.enc(x[:, :, 8:])

    def decode(self, h, rel):
        return self.dec(h, rel)


AMEND_TYPES = ["rotg0.5_m64", "rotg1_m64", "rotg2_m64", "rotg4_m64", "penl0.1_m64", "penl1_m64"]


class RotModel(nn.Module):
    """Amendment lever (i): MLP encoder, then a fixed random orthogonal rotation and tanh(gain * .); trained end to end."""

    def __init__(self, m, gain, seed=0):
        super().__init__()
        self.enc = E.MLPEnc(m)
        self.dec = E.MLPDec(m)
        Q_, _ = np.linalg.qr(np.random.default_rng(90_000 + seed).normal(size=(m, m)))
        self.register_buffer("R", torch.tensor(Q_, dtype=torch.float32))
        self.gain = gain

    def encode(self, x):
        return torch.tanh(self.gain * (self.enc(x) @ self.R))

    def decode(self, h, rel):
        return self.dec(h, rel)


_orig_make = E.make_model
_SEED = [0]


def make_model(arch, m):
    if arch == "asym":
        return SumModel(m, 0.5)
    if arch == "blend":
        return SumModel(m, 1.0)
    if arch.startswith("rotg"):
        return RotModel(m, float(arch[4:]), _SEED[0])
    if arch.startswith("penl"):
        return _orig_make("mlp", m)
    return _orig_make(arch, m)


E.make_model = make_model


def r2(p, t):
    return E.r2(p, t)


def train_pen(arch, m, V, seed, steps, refit=50):
    """e2_glyph.train_model with an anti-recovery penalty lambda * R^2 of a linear (ridge) probe of the state on the
    training glyphs (both roles), probe refit on all training composites every `refit` steps; R^2 is measured on the batch."""
    lam = float(arch[4:])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    world = E.World(seed)
    vocab = rng.normal(size=(V, E.Q))
    fresh = rng.normal(size=(64, E.Q))
    train, heldout, strong = E.splits(V, rng)
    model = make_model(arch, m)
    init_model = __import__("copy").deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    cache = {r: torch.tensor(world.render(vocab[train[:, 0]], vocab[train[:, 1]], r), dtype=torch.float32) for r in (0, 1)}
    gc = torch.tensor(np.concatenate([world.glyph(vocab[train[:, 0]]).reshape(len(train), -1),
                                      world.glyph(vocab[train[:, 1]]).reshape(len(train), -1)], 1), dtype=torch.float32)
    t0 = time.time()
    W = None
    for step in range(steps):
        if step % refit == 0:
            with torch.no_grad():
                Hall = torch.cat([model.encode(cache[0]), model.encode(cache[1])])
                Yall = torch.cat([gc, gc])
                mu, sd = Hall.mean(0), Hall.std(0) + 1e-6
                X = (Hall - mu) / sd
                ym = Yall.mean(0)
                W = torch.linalg.solve(X.T @ X + 1.0 * torch.eye(m), X.T @ (Yall - ym))
        idx = torch.randint(0, len(train), (256,))
        rin = torch.randint(0, 2, (256,))
        rout = torch.randint(0, 2, (256,))
        x = torch.where(rin.view(-1, 1, 1) == 0, cache[0][idx], cache[1][idx])
        y = torch.where(rout.view(-1, 1, 1) == 0, cache[0][idx], cache[1][idx])
        h = model.encode(x)
        loss = torch.nn.functional.mse_loss(model.decode(h, rout), y)
        pred = ((h - mu) / sd) @ W + ym
        tgt = gc[idx]
        r2b = 1 - ((pred - tgt) ** 2).sum() / (((tgt - tgt.mean(0)) ** 2).sum() + 1e-9)
        total = loss + lam * torch.clamp(r2b, min=0.0)
        opt.zero_grad(); total.backward(); opt.step(); sched.step()
    model.eval(); init_model.eval()
    return dict(model=model, init_model=init_model, world=world, vocab=vocab, fresh=fresh, train=train, heldout=heldout, strong=strong,
                loss=float(loss), train_secs=time.time() - t0, rng=rng)


def train_gated(arch, m, V, seed):
    _SEED[0] = seed
    for steps in ATTEMPTS:
        ctx = train_pen(arch, m, V, seed, steps) if arch.startswith("penl") else E.train_model(arch, m, V, seed, steps)
        bench = benchmark(ctx)
        ctx["steps"], ctx["bench"] = steps, bench
        if bench["bench"] >= GATE:
            break
    return ctx


def enc_(model, world, za, zb, rin):
    with torch.no_grad():
        return model.encode(torch.tensor(world.render(za, zb, rin), dtype=torch.float32)).numpy()


def dec_(model, h, rout=0):
    with torch.no_grad():
        return model.decode(torch.tensor(h, dtype=torch.float32), torch.full((len(h),), rout, dtype=torch.long)).numpy()


def benchmark(ctx):
    model, world, vocab = ctx["model"], ctx["world"], ctx["vocab"]
    out = {}
    for name in ("heldout", "strong"):
        pr = ctx[name]
        za, zb = vocab[pr[:, 0]], vocab[pr[:, 1]]
        s = []
        for rin in (0, 1):
            h = enc_(model, world, za, zb, rin)
            for rout in (0, 1):
                s.append(r2(dec_(model, h, rout), world.render(za, zb, rout)))
        out[name] = float(np.mean(s))
        out[name + "_r00"] = s[0]
    return dict(bench=out["heldout"], strong=out["strong"], bench_r00=out["heldout_r00"])


def kappa_of(ctx, arch, m, seed):
    model, world = ctx["model"], ctx["world"]
    prng = np.random.default_rng(20_000 + seed)  # the streams of e2_glyph.run
    pool = prng.normal(size=(400, E.Q))
    pool_pairs = prng.integers(0, 400, (2000, 2))
    prng.normal(size=(256, E.Q)); fresh_p = prng.normal(size=(256, E.Q))
    fp = np.stack([np.arange(0, 256, 2), np.arange(1, 256, 2)], 1)
    fp = np.concatenate([fp, fp[:, ::-1]])
    G = lambda z: world.glyph(z).reshape(len(z), -1)
    za, zb = pool[pool_pairs[:, 0]], pool[pool_pairs[:, 1]]
    fa, fb = fresh_p[fp[:, 0]], fresh_p[fp[:, 1]]
    out = {}
    for rin in (0, 1):
        Hf, He = enc_(model, world, za, zb, rin), enc_(model, world, fa, fb, rin)
        mu, sd = Hf.mean(0), Hf.std(0) + 1e-6
        rs = []
        for gt, te in ((G(za), G(fa)), (G(zb), G(fb))):
            lin = RidgeCV(alphas=np.logspace(-4, 3, 15)).fit((Hf - mu) / sd, gt)
            rs.append(E.r2(lin.predict((He - mu) / sd), te))
        out[f"probe_r{rin}"] = float(np.mean(rs))
    refs = e2_refs.run(8, seed)
    E.SECOND["rel"] = "over"
    cc, ss = refs[f"concat_m{m}"], refs[f"sum_m{m}"]
    out.update(ref_concat=cc, ref_sum=ss, kappa=float((out["probe_r1"] - ss) / (cc - ss)),
               kappa_r0=float((out["probe_r0"] - ss) / (cc - ss)))
    return out


def t1_t4(ctx, seed):
    model, world, vocab = ctx["model"], ctx["world"], ctx["vocab"]
    G = lambda z: world.glyph(z).reshape(len(z), -1)
    V = len(vocab)
    allp = np.array([(i, j) for i in range(V) for j in range(V) if i != j])
    rng = np.random.default_rng(60_000 + seed)
    newg = rng.normal(size=(8, E.Q))
    fresh = rng.normal(size=(16, E.Q))
    base_X = {r: enc_(model, world, vocab[allp[:, 0]], vocab[allp[:, 1]], r) for r in (0, 1)}
    base_Y = np.concatenate([G(vocab[allp[:, 0]]), G(vocab[allp[:, 1]])], 1)
    order = [np.concatenate([rng.permutation(V), rng.permutation(V)]) for _ in newg]
    res = {}
    preds1 = {k: [] for k in (1, 4, 16)}
    preds4 = []
    t1, t4 = [], []
    for gi, g in enumerate(newg):
        gz = np.repeat(g[None], len(fresh), 0)
        for k in (1, 4, 16):
            pz = vocab[order[gi][:k]]
            gk = np.repeat(g[None], k, 0)
            X = np.concatenate([base_X[0], base_X[1], enc_(model, world, gk, pz, 0), enc_(model, world, gk, pz, 1)])
            Y = np.concatenate([base_Y, base_Y, np.concatenate([G(gk), G(pz)], 1), np.concatenate([G(gk), G(pz)], 1)])
            mu, sd = X.mean(0), X.std(0) + 1e-6
            lin = RidgeCV(alphas=np.logspace(-4, 3, 15)).fit((X - mu) / sd, Y)
            for rin in (0, 1):
                p1 = lin.predict((enc_(model, world, gz, fresh, rin) - mu) / sd)[:, :64]
                preds1[k].append((p1, G(gz), rin))
                if k == 16:
                    p4 = lin.predict((enc_(model, world, fresh, gz, rin) - mu) / sd)[:, 64:]
                    preds4.append((p4, G(gz), rin))
    for k in (1, 4, 16):
        P = np.concatenate([p for p, _, _ in preds1[k]]); T = np.concatenate([t for _, t, _ in preds1[k]])
        res[f"T1_k{k}"] = float(r2(P, T))
    P = np.concatenate([p for p, _, _ in preds4]); T = np.concatenate([t for _, t, _ in preds4])
    res["T4"] = float(r2(P, T))
    return res


def t2_t3(ctx, seed):
    """e15 'write' procedure (copied step for step; V = 8) and the e21 'write' edit on the same role readout."""
    model, world, vocab, heldout = ctx["model"], ctx["world"], ctx["vocab"], ctx["heldout"]
    V = len(vocab)
    rng = np.random.default_rng(30_000 + seed)
    Gs = world.glyph(rng.normal(size=(4000, E.Q))).reshape(4000, -1)
    gmu = Gs.mean(0)
    _, _, Vt = np.linalg.svd(Gs - gmu, full_matrices=False)
    code = lambda z: (world.glyph(z).reshape(len(z), -1) - gmu) @ Vt[:K].T
    enc0 = lambda za, zb: enc_(model, world, za, zb, 0)
    pool = rng.normal(size=(400, E.Q)); pp = rng.integers(0, 400, (2000, 2))
    H = enc0(pool[pp[:, 0]], pool[pp[:, 1]])
    X = np.concatenate([code(pool[pp[:, 0]]), code(pool[pp[:, 1]])], 1)
    fit = Ridge(alpha=1e-3).fit(X, H)
    c, B1, B2 = fit.intercept_, fit.coef_[:, :K], fit.coef_[:, K:]
    U = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(H, X)
    new = rng.normal(size=(N_NEW, E.Q))
    partners = vocab[rng.integers(0, V, (N_NEW, 5))]
    old_codes = {}
    for i, z in enumerate(vocab):
        oth = vocab[rng.integers(0, V, 8)]
        old_codes[i] = U.predict(enc0(np.repeat(z[None], 8, 0), oth))[:, :K].mean(0)
    ev_old_idx = rng.integers(0, V, (N_NEW, 8))
    ev_old = vocab[ev_old_idx]
    ho = heldout[:256]
    stored = []
    for i in range(N_NEW):
        za, zb = np.repeat(new[i:i + 1], 5, 0), partners[i]
        stored.append(U.predict(enc0(za, zb))[:, :K].mean(0))
    k = N_NEW
    out = {}
    a_new = np.repeat(new[:k], 8, 0); o = ev_old[:k].reshape(-1, E.Q); oi = ev_old_idx[:k].reshape(-1)
    pair = rng.permutation(k)
    en = np.repeat(np.array(stored[:k]), 8, 0); eo = np.array([old_codes[j] for j in oi])
    for tag, (za, zb), (ea, eb) in (("role1", (a_new, o), (en, eo)), ("role2", (o, a_new), (eo, en))):
        out[tag] = r2(dec_(model, c + ea @ B1.T + eb @ B2.T), world.render(za, zb, 0))
    za, zb = new[:k], new[pair]
    keep = np.arange(k) != pair
    st = np.array(stored[:k])
    out["newnew"] = r2(dec_(model, c + st[np.arange(k)[keep]] @ B1.T + st[pair[keep]] @ B2.T), world.render(za[keep], zb[keep], 0))
    za, zb = vocab[ho[:, 0]], vocab[ho[:, 1]]
    out["old_image"] = r2(dec_(model, enc0(za, zb)), world.render(za, zb, 0))
    oc = np.array([old_codes[j] for j in range(V)])
    out["old_written"] = r2(dec_(model, c + oc[ho[:, 0]] @ B1.T + oc[ho[:, 1]] @ B2.T), world.render(za, zb, 0))
    res = dict(T2_old=out["old_image"], T2_old_written=out["old_written"], T2_added=float(np.mean([out["role1"], out["role2"], out["newnew"]])),
               T2_role1=out["role1"], T2_role2=out["role2"], T2_newnew=out["newnew"])
    # T3: e21 write on the role-1 readout of the same state (fresh test glyphs, BESIDE in, BESIDE out)
    trng = np.random.default_rng(70_000 + seed)
    ta, tb, td = trng.normal(size=(128, E.Q)), trng.normal(size=(128, E.Q)), trng.normal(size=(128, E.Q))
    W = U.coef_[:K].T  # m x K : code1 = h W + b
    b = U.intercept_[:K]
    h0 = enc0(ta, tb)
    pred = h0 @ W + b
    hn = h0 + (code(td) - pred) @ np.linalg.pinv(W)
    tgt = world.render(td, tb, 0)
    o3 = dec_(model, hn)
    res["T3"] = r2(o3, tgt)
    res["T3_role1_half"] = r2(o3[:, :, :8], tgt[:, :, :8])
    res["T3_role2_half"] = r2(o3[:, :, 8:], tgt[:, :, 8:])
    res["T3_noedit"] = r2(dec_(model, h0), world.render(ta, tb, 0))
    return res


def t5(ctx, seed, n_trials=8, n_test=200):
    """Amendment (ii): 2-layer MLP head (hidden 64), 200 Adam steps (lr 1e-2, full batch) on the frozen state, k in {4, 16}
    wholes.  same: are the two glyphs the same (train and test glyphs all new, balanced).  role: which role holds the new
    glyph g (one head per g; test wholes pair g with fresh partners).  Scores are accuracies; chance 0.5."""
    model, world = ctx["model"], ctx["world"]
    m = model.encode(torch.zeros(1, *E.CANVAS)).shape[1]
    trng = np.random.default_rng(80_000 + seed)

    def head_fit(X, y, tseed):
        torch.manual_seed(tseed)
        net = nn.Sequential(nn.Linear(m, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
        for _ in range(200):
            loss = nn.functional.cross_entropy(net(Xt), yt)
            opt.zero_grad(); loss.backward(); opt.step()
        return net

    def acc(net, X, y):
        with torch.no_grad():
            return float((net(torch.tensor(X, dtype=torch.float32)).argmax(1).numpy() == y).mean())

    def states_mixed(za, zb):  # random input relation per whole
        rin = trng.integers(0, 2, len(za))
        H = np.zeros((len(za), m), dtype=np.float32)
        for r in (0, 1):
            s = rin == r
            if s.any():
                H[s] = enc_(model, world, za[s], zb[s], r)
        # standardise with the statistics of 200 reference wholes
        return H

    ref = states_mixed(trng.normal(size=(200, E.Q)), trng.normal(size=(200, E.Q)))
    mu, sd = ref.mean(0), ref.std(0) + 1e-6
    out = {}
    for k in (4, 16):
        sa, ro = [], []
        for t in range(n_trials):
            # same / different
            def sample_same(n):
                a = trng.normal(size=(n, E.Q)); b = trng.normal(size=(n, E.Q))
                same = np.arange(n) % 2 == 0
                b[same] = a[same]
                return a, b, (~same).astype(np.int64)  # label 1 = different
            a, b, y = sample_same(k)
            net = head_fit((states_mixed(a, b) - mu) / sd, y, 100 * seed + t)
            a, b, y = sample_same(n_test)
            sa.append(acc(net, (states_mixed(a, b) - mu) / sd, y))
            # which role holds g
            g = trng.normal(size=(1, E.Q))
            def sample_role(n):
                p = trng.normal(size=(n, E.Q)); gg = np.repeat(g, n, 0)
                r = (np.arange(n) % 2).astype(np.int64)  # 0: g in role 1; 1: g in role 2
                za = np.where(r[:, None] == 0, gg, p); zb = np.where(r[:, None] == 0, p, gg)
                return za, zb, r
            za, zb, y = sample_role(k)
            net = head_fit((states_mixed(za, zb) - mu) / sd, y, 100 * seed + 50 + t)
            za, zb, y = sample_role(n_test)
            ro.append(acc(net, (states_mixed(za, zb) - mu) / sd, y))
        out[f"T5_same_k{k}"], out[f"T5_role_k{k}"] = float(np.mean(sa)), float(np.mean(ro))
    out["T5"] = float(np.mean([out[f"T5_{a}_k{k}"] for a in ("same", "role") for k in (4, 16)]))
    return out


def run(tname, V, seed, t5_only=False):
    arch, mm = tname.split("_m")
    m = int(mm)
    t0 = time.time()
    ctx = train_gated(arch, m, V, seed)
    res = dict(type=tname, arch=arch, m=m, V=V, seed=seed, steps=ctx["steps"], final_loss=ctx["loss"], **ctx["bench"])
    res["pass"] = bool(res["bench"] >= GATE)
    res.update(kappa_of(ctx, arch, m, seed))
    res.update(t5(ctx, seed))
    if not t5_only:
        res.update(t1_t4(ctx, seed))
        res.update(t2_t3(ctx, seed))
    res["secs"] = time.time() - t0
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", default=",".join(TYPES))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--V", type=int, default=8)
    ap.add_argument("--outdir", default="results/e46")
    ap.add_argument("--t5only", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    E.SECOND["rel"] = "over"
    os.makedirs(a.outdir, exist_ok=True)
    for seed in map(int, a.seeds.split(",")):
        for t in a.types.split(","):
            fn = os.path.join(a.outdir, f"{t}_V{a.V}_s{seed}" + ("_t5only" if a.t5only else "") + ".json")
            if os.path.exists(fn):
                continue
            r = run(t, a.V, seed, a.t5only)
            with open(fn + ".tmp", "w", encoding="utf-8") as f:
                json.dump(r, f, indent=1)
            os.replace(fn + ".tmp", fn)
            print(t, seed, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
