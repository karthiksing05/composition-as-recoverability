"""E44: reader class against reader breadth (PLAN_R9 section E44).

Frozen encoder of a V = 8 network (m = 64, trained as e2_redecode: 4000 steps).  Readers are fitted on the frozen
state with matched training parts at three breadths: (i) the 8 training glyphs, (ii) 64 other glyphs,
(iii) 400 glyphs.  Reader classes: ridge linear probe; MLP probes of hidden width 16/64/256 (glyph pixels out);
new decoder of the network's own architecture (composite out).  Every reader is scored on the rendered composite
(mean R^2 over input relation x output relation).  Probes predict both role glyphs and the composite is rendered by
the fixed relation renderer.
Scores: new = 128 fresh pairs (never seen by the network or any reader); swapped = the same 128 pairs with roles
exchanged (b, a); ho = held-out 20% of ordered pairs of the reader's own glyphs.  Control task (Hewitt & Liang): same
reader, same input states, targets built from random per-glyph parts (glyphs of independent random latents);
control R^2 on the held-out pairs of the reader's glyphs.  Selectivity = real ho R^2 - control ho R^2.
All readers are fitted on the 80% training pairs of their breadth.
"""
import argparse, copy, json, os, warnings
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
import e2_glyph as E

warnings.filterwarnings("ignore")
NPAIR_III = 4000


def states(model, world, Z, pairs):
    """Frozen-encoder states of both input relations; returns {rin: h}."""
    za, zb = Z[pairs[:, 0]], Z[pairs[:, 1]]
    with torch.no_grad():
        return {r: model.encode(torch.tensor(world.render(za, zb, r), dtype=torch.float32)).numpy() for r in (0, 1)}


def render_g(ga, gb, rel):
    out = np.zeros((len(ga), *E.CANVAS))
    if rel == 0:
        out[:, :, :8], out[:, :, 8:] = ga.reshape(-1, 8, 8), gb.reshape(-1, 8, 8)
    else:
        out[:, :, 4:12] = ga.reshape(-1, 8, 8) + gb.reshape(-1, 8, 8)[:, :, ::-1]
    return out


def score_probe(pred_fn, H, world, za, zb):
    """pred_fn: h -> (n,128) glyph pairs.  Mean R^2 over rin x rout of rendered composites."""
    s = []
    for rin in (0, 1):
        p = pred_fn(H[rin])
        for rout in (0, 1):
            s.append(E.r2(render_g(p[:, :64], p[:, 64:], rout), world.render(za, zb, rout)))
    return float(np.mean(s))


def score_dec(model, H, world, za, zb):
    s = []
    with torch.no_grad():
        for rin in (0, 1):
            h = torch.tensor(H[rin], dtype=torch.float32)
            for rout in (0, 1):
                o = model.decode(h, torch.full((len(h),), rout, dtype=torch.long)).numpy()
                s.append(E.r2(o, world.render(za, zb, rout)))
    return float(np.mean(s))


def fit_probe(kind, Htr, Ytr, seed):
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-6
    X = (Htr - mu) / sd
    if kind == "linear":
        # ridge strength chosen by leave-one-out (closed form, RidgeCV)
        from sklearn.linear_model import RidgeCV
        r = RidgeCV(alphas=np.logspace(-4, 3, 15)).fit(X, Ytr)
    else:
        w = int(kind[3:])
        r = MLPRegressor(hidden_layer_sizes=(w,), alpha=1e-3, max_iter=1000, random_state=seed, learning_rate_init=1e-3).fit(X, Ytr)
    return lambda h: r.predict((h - mu) / sd)


def train_decoder(model, Htr, Ytr, steps, seed):
    """Re-initialised own-architecture decoder on frozen states; Htr/Ytr dicts over relation."""
    torch.manual_seed(10_000 + seed)
    model = copy.deepcopy(model)
    dec = model.gdec if isinstance(model, E.SlotModel) else model.dec
    for mod in dec.modules():
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    for p in model.enc.parameters():
        p.requires_grad_(False)
    hc = {r: torch.tensor(Htr[r], dtype=torch.float32) for r in (0, 1)}
    yc = {r: torch.tensor(Ytr[r], dtype=torch.float32) for r in (0, 1)}
    n = len(hc[0])
    opt = torch.optim.Adam(dec.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        idx = torch.randint(0, n, (256,))
        rin = torch.randint(0, 2, (256,))
        rout = torch.randint(0, 2, (256,))
        h = torch.where(rin.view(-1, 1) == 0, hc[0][idx], hc[1][idx])
        y = torch.where(rout.view(-1, 1, 1) == 0, yc[0][idx], yc[1][idx])
        loss = F.mse_loss(model.decode(h, rout), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    model.eval()
    return model


def run(arch, seed, m, V, steps):
    ctx = E.train_model(arch, m, V, seed, steps)
    model, world, vocab = ctx["model"], ctx["world"], ctx["vocab"]
    prng = np.random.default_rng(20_000 + seed)
    pool = prng.normal(size=(400, E.Q)); prng.integers(0, 400, (2000, 2))
    fresh_b = prng.normal(size=(256, E.Q))
    fp = np.stack([np.arange(0, 256, 2), np.arange(1, 256, 2)], 1)
    newp, swp = fp, fp[:, ::-1]
    nrng = np.random.default_rng(30_000 + seed)
    Pn = nrng.normal(size=(64, E.Q))
    qrng = np.random.default_rng(40_000 + seed)
    allp = lambda n: np.array([(i, j) for i in range(n) for j in range(n) if i != j])
    p3 = qrng.integers(0, 400, (NPAIR_III * 2, 2)); p3 = p3[p3[:, 0] != p3[:, 1]][:NPAIR_III]
    breadths = {"i": (vocab, allp(8)), "ii": (Pn, allp(64)), "iii": (pool, p3)}
    Hnew = states(model, world, fresh_b, newp)
    Hsw = states(model, world, fresh_b, swp)
    zn = (fresh_b[newp[:, 0]], fresh_b[newp[:, 1]])
    zs = (fresh_b[swp[:, 0]], fresh_b[swp[:, 1]])
    out = dict(arch=arch, seed=seed, m=m, V=V, steps=steps, rows=[])
    kinds = ["linear", "mlp16", "mlp64", "mlp256", "decoder"]
    for bname, (Z, pairs) in breadths.items():
        r = np.random.default_rng(50_000 + seed)
        perm = r.permutation(len(pairs)); ntr = int(0.8 * len(pairs))
        tr, ho = pairs[perm[:ntr]], pairs[perm[ntr:]]
        Zc = r.normal(size=(len(Z), E.Q))  # control: random per-glyph part
        Htr, Hho = states(model, world, Z, tr), states(model, world, Z, ho)
        za_ho, zb_ho = Z[ho[:, 0]], Z[ho[:, 1]]
        zca_ho, zcb_ho = Zc[ho[:, 0]], Zc[ho[:, 1]]
        for kind in kinds:
            row = dict(kind=kind, breadth=bname, n_glyphs=len(Z), n_pairs_fit=int(ntr))
            for task in ("real", "ctl"):
                ZT = Z if task == "real" else Zc
                if kind == "decoder":
                    Y = {rr: world.render(ZT[tr[:, 0]], ZT[tr[:, 1]], rr) for rr in (0, 1)}
                    mdl = train_decoder(model, Htr, Y, steps, seed)
                    if task == "real":
                        row["new"] = score_dec(mdl, Hnew, world, *zn)
                        row["swapped"] = score_dec(mdl, Hsw, world, *zs)
                        row["ho_real"] = score_dec(mdl, Hho, world, za_ho, zb_ho)
                    else:
                        row["ho_ctl"] = score_dec(mdl, Hho, world, zca_ho, zcb_ho)
                else:
                    Hs = np.concatenate([Htr[0], Htr[1]])
                    gt = np.concatenate([world.glyph(ZT[tr[:, 0]]).reshape(len(tr), -1), world.glyph(ZT[tr[:, 1]]).reshape(len(tr), -1)], 1)
                    fn = fit_probe(kind, Hs, np.concatenate([gt, gt]), seed)
                    if task == "real":
                        row["new"] = score_probe(fn, Hnew, world, *zn)
                        row["swapped"] = score_probe(fn, Hsw, world, *zs)
                        row["ho_real"] = score_probe(fn, Hho, world, za_ho, zb_ho)
                    else:
                        row["ho_ctl"] = score_probe(fn, Hho, world, zca_ho, zcb_ho)
            row["ctl"] = row["ho_ctl"]
            row["selectivity"] = row["ho_real"] - row["ho_ctl"]
            out["rows"].append(row)
            print(arch, seed, bname, kind, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", default="mlp,cnn,slot")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--V", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--outdir", default="results/e44")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    E.SECOND["rel"] = "over"
    os.makedirs(a.outdir, exist_ok=True)
    for seed in map(int, a.seeds.split(",")):
        for arch in a.archs.split(","):
            fn = os.path.join(a.outdir, f"{arch}_m{a.m}_V{a.V}_s{seed}.json")
            if os.path.exists(fn):
                continue
            res = run(arch, seed, a.m, a.V, a.steps)
            with open(fn + ".tmp", "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1)
            os.replace(fn + ".tmp", fn)
