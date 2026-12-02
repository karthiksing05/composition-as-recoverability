"""E54 evaluation tracks W, ID, S1-S5 (PLAN_R11 "Tracks").  A system is anything with state(b) -> h (n, 128) and read(h, role).
Probe protocol follows e43_falsifier.Probe / e53_constructed (ridge from a shared SVD, penalty chosen on validation wholes,
R^2 and role accuracy scored on fresh parts, kappa = (rec - rec_sum) / (rec_sem - rec_sum), shuffled-role floor, MLP selectivity);
reimplemented here because e43_falsifier imports transformers.  Every part split is the registered one: fits use P_train / P_probe,
selection P_val, scoring P_test.
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import e54_data as D
import e54_ref as R

ALPHAS = np.logspace(-3, 5, 17)
GROUPS = dict(L=[("canon", dict(phr=0)), ("conv", dict(phr=1))], S=[(v, dict(variant=v)) for v in D.VARIANTS], T=[("T", {})])
R2S = lambda p, t: float(1 - ((p - t) ** 2).sum() / ((t - t.mean(0)) ** 2).sum())


# ---------------------------------------------------------------- part access and whole sampling
def PA(ctx, fmt):
    return ctx["parts"]["attr" if fmt == "L" else "glyph"]


def pairs_idx(rng, na, nb, n, same):
    ia = rng.integers(0, na, n); ib = rng.integers(0, nb, n)
    if same:
        bad = ia == ib
        while bad.any():
            ib = np.where(bad, rng.integers(0, nb, n), ib); bad = ia == ib
    return ia, ib


def wholes(ctx, fmt, rng, f, g, grp=None, held=False, pool=None):
    """f, g part arrays; grp: dict(phr=..) / dict(variant=..) / None (S: the three variants mixed in equal parts)."""
    grp = grp or {}
    if fmt == "S" and "variant" not in grp:
        parts = np.array_split(np.arange(len(f)), 3)
        return R.cat([R.make_batch(ctx, fmt, f[p], g[p], rng, variant=v, pool=pool) for p, v in zip(parts, D.VARIANTS)])
    return R.make_batch(ctx, fmt, f, g, rng, variant=grp.get("variant", "fixed"), phr=grp.get("phr"), held=held, pool=pool)


def train_wholes(ctx, fmt, rng, n, extra_pairs=None):
    P = PA(ctx, fmt)["train"]
    tp = ctx["pairs"][0]
    sel = tp[rng.integers(0, len(tp), n)]
    return wholes(ctx, fmt, rng, P[sel[:, 0]], P[sel[:, 1]], pool=P)


def acc(sysm, b):
    a, c = R.answers(sysm, b)
    return dict(fig=float(a.float().mean()), gnd=float(c.float().mean()), acc=float((a.float().mean() + c.float().mean()) / 2))


# ---------------------------------------------------------------- W / ID
def track_W(ctx, fmt, sysm, rng, n=900):
    P = PA(ctx, fmt)["train"]; out = {}
    for tag, pr in (("ID", ctx["pairs"][0]), ("W", ctx["pairs"][1])):
        for gn, grp in GROUPS[fmt]:
            sel = pr[rng.integers(0, len(pr), n)]
            b = wholes(ctx, fmt, rng, P[sel[:, 0]], P[sel[:, 1]], grp, pool=P)
            out[f"{tag}/{gn}"] = acc(sysm, b)
            if fmt != "L":
                with torch.no_grad():  # secondary: rendering R^2 of the figure answer through the part decoder
                    h = sysm.state(b); im = ctx["enc"].decode(sysm.read(h, 0))
                    out[f"{tag}/{gn}"]["render_r2_fig"] = R2S(im.flatten(1), b["imfig"])
    return out


# ---------------------------------------------------------------- S1
def track_S1(ctx, fmt, sysm, rng, per=10):
    PT, Pt = PA(ctx, fmt)["train"], PA(ctx, fmt)["test"]
    pool = np.concatenate([PT, Pt]); out = {}
    for gn, grp in GROUPS[fmt]:
        res = {}
        for role in ("fig", "gnd"):
            ip = np.repeat(np.arange(len(Pt)), per); iq = rng.integers(0, len(pool), len(ip))
            bad = np.all(pool[iq] == Pt[ip], axis=tuple(range(1, pool.ndim))); iq = np.where(bad, 0, iq)
            p, q = Pt[ip], pool[iq]
            b = wholes(ctx, fmt, rng, p if role == "fig" else q, q if role == "fig" else p, grp, pool=pool)
            a = acc(sysm, b)
            res[role] = a[role]                      # accuracy of the answer about the NEW part in its role
        res["mean"] = (res["fig"] + res["gnd"]) / 2
        out[gn] = res
    return out


# ---------------------------------------------------------------- S2 (interchange)
def make_pair_batches(ctx, fmt, rng, split, n, grp):
    """base whole (F, G), source whole (C, G2), all parts from `split`."""
    P = PA(ctx, fmt)[split]
    ia, ib = pairs_idx(rng, len(P), len(P), n, True)
    ic = rng.integers(0, len(P), n); ic = np.where((ic == ia), (ic + 1) % len(P), ic)
    ig2 = rng.integers(0, len(P), n); ig2 = np.where((ig2 == ic) | (ig2 == ib), (ig2 + 2) % len(P), ig2)
    ig2 = np.where(ig2 == ic, (ig2 + 1) % len(P), ig2)
    base = wholes(ctx, fmt, rng, P[ia], P[ib], grp, pool=P)
    src = wholes(ctx, fmt, rng, P[ic], P[ig2], grp, pool=P)
    return base, src


def mixed_pair_batches(ctx, fmt, rng, split, n):
    bs = [make_pair_batches(ctx, fmt, rng, split, n // len(GROUPS[fmt]), g) for _, g in GROUPS[fmt]]
    return R.cat([x[0] for x in bs]), R.cat([x[1] for x in bs])


def interchange(hb, hs, M, r):
    ub, us = hb @ M, hs @ M
    return torch.cat([us[:, :r], ub[:, r:]], 1) @ M.T


def fit_das(sysm, base, src, r, steps=300, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    lin = nn.Linear(R.DH, R.DH, bias=False).to(base["fig"].device)
    lin = nn.utils.parametrizations.orthogonal(lin)
    opt = torch.optim.Adam(lin.parameters(), lr)
    with torch.no_grad():
        hb, hs = sysm.state(base), sysm.state(src)
    for st in range(steps):
        he = interchange(hb, hs, lin.weight.T, r)
        loss = ((sysm.read(he, 0) - src["Tfig"]) ** 2).mean() + ((sysm.read(he, 1) - base["Tgnd"]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return lin.weight.T.detach().clone(), float(loss)


@torch.no_grad()
def edit_scores(sysm, base, src, he):
    r0, r1 = sysm.read(he, 0), sysm.read(he, 1)
    if base["fmt"] == "L":
        pf, pg = r0.reshape(-1, D.NA, D.NV).argmax(-1), r1.reshape(-1, D.NA, D.NV).argmax(-1)
        fC = (pf == src["fvals"]).all(1); gK = (pg == base["gvals"]).all(1); stay = (pf == base["fvals"]).all(1)
    else:
        cands = torch.stack([src["Tfig"], base["Tfig"], base["Tgnd"], torch.roll(src["Tfig"], 1, 0)], 1)
        nn_ = lambda r: ((r[:, None] - cands) ** 2).sum(-1).argmin(1)
        a0, a1 = nn_(r0), nn_(r1)
        fC, gK, stay = a0 == 0, a1 == 2, a0 == 1
    f = lambda x: float(x.float().mean())
    return dict(fig_to_C=f(fC), gnd_kept=f(gK), fig_stays=f(stay))


def track_S2(ctx, fmt, sysm, rng, ranks=(8, 16, 32), n_fit=1200, n_test=600):
    fb, fs = mixed_pair_batches(ctx, fmt, rng, "probe", n_fit)
    out = {}
    g = torch.Generator().manual_seed(2)
    tests = {gn: make_pair_batches(ctx, fmt, rng, "test", n_test, grp) for gn, grp in GROUPS[fmt]}
    for r in ranks:
        M, loss = fit_das(sysm, fb, fs, r)
        Mr, _ = torch.linalg.qr(torch.randn(R.DH, R.DH, generator=g)); Mr = Mr.to(M.device)
        for gn, grp in GROUPS[fmt]:
            base, src = tests[gn]
            with torch.no_grad():
                hb, hs = sysm.state(base), sysm.state(src)
                e = edit_scores(sysm, base, src, interchange(hb, hs, M, r))
                c = edit_scores(sysm, base, src, interchange(hb, hs, Mr, r))
            e["ctrl_fig_to_C"] = c["fig_to_C"]; e["ctrl_gnd_kept"] = c["gnd_kept"]; e["fit_loss"] = loss
            out[f"r{r}/{gn}"] = e
    # pass = some rank meets fig->C >= .8 and ground kept >= .8 in every group, with the random control <= .1
    ok = {}
    for r in ranks:
        cells = [out[f"r{r}/{gn}"] for gn, _ in GROUPS[fmt]]
        ok[r] = dict(pass_=all(c["fig_to_C"] >= .8 and c["gnd_kept"] >= .8 for c in cells), ctrl_ok=all(c["ctrl_fig_to_C"] <= .1 for c in cells),
                     min_fig_to_C=min(c["fig_to_C"] for c in cells), min_gnd_kept=min(c["gnd_kept"] for c in cells))
    out["summary"] = ok
    return out


# ---------------------------------------------------------------- probes
class Ridge:
    def __init__(self, Xf, Xv):
        self.mu = Xf.mean(0)
        self.U, self.s, self.Vt = torch.linalg.svd(Xf - self.mu, full_matrices=False)
        self.Zv = (Xv - self.mu) @ self.Vt.T

    def solve(self, Tf, Tv):
        ym = Tf.mean(0); UtY = self.U.T @ (Tf - ym); best = None
        for a in ALPHAS:
            Wp = (self.s / (self.s ** 2 + a))[:, None] * UtY
            sc = R2S(self.Zv @ Wp + ym, Tv)
            if best is None or sc > best[0]:
                best = (sc, a, Wp)
        self.sol = (self.Vt.T @ best[2], ym); self.alpha = float(best[1])
        return self

    def predict(self, X):
        return (X - self.mu) @ self.sol[0] + self.sol[1]


def role_acc(p, tg, ot):
    return float((((p - tg) ** 2).sum(1) < ((p - ot) ** 2).sum(1)).float().mean())


def states(sysm, b, bs=1000):
    with torch.no_grad():
        return torch.cat([sysm.state(R.sub(b, torch.arange(i, min(i + bs, b["n"]), device=b["fig"].device))) for i in range(0, b["n"], bs)])


def mlp_r2(Xf, Tf, Xv, Tv, Xt, Tt, seed=0, epochs=120):
    torch.manual_seed(seed)
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    net = nn.Sequential(nn.Linear(Xf.shape[1], 256), nn.ReLU(), nn.Linear(256, Tf.shape[1])).to(Xf.device)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); best = (-1e9, None)
    for ep in range(epochs):
        perm = torch.randperm(len(Xf), device=Xf.device)
        for i in range(0, len(Xf), 128):
            j = perm[i:i + 128]
            loss = ((net((Xf[j] - mu) / sd) - Tf[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 9:
            with torch.no_grad():
                sv = R2S(net((Xv - mu) / sd), Tv)
                if sv > best[0]:
                    best = (sv, R2S(net((Xt - mu) / sd), Tt))
    return best[1]


def kappas(H, T, fmt, seed=0, mlp=True, rows_t=None):
    """H = dict(fit, val, test) states; T = dict(split -> dict(fig, gnd, first, second) declared part vectors).
    returns kappa by meaning / by position / vs shuffled-role floor, MLP gap, raw R^2s.  rows_t: optional boolean mask of test rows to score."""
    g = np.random.default_rng(54_500 + seed)
    k = T["fit"]["fig"].shape[1]
    Pc = torch.tensor(g.normal(size=(2 * k, R.DH)) / np.sqrt(2 * k), dtype=torch.float32, device=H["fit"].device)
    Ps = torch.tensor(g.normal(size=(k, R.DH)) / np.sqrt(k), dtype=torch.float32, device=H["fit"].device)
    sel = (lambda x: x) if rows_t is None else (lambda x: x[rows_t])
    def rec_of(Hs, names, swap=None):
        rf = Ridge(Hs["fit"], Hs["val"]); out = []
        for nm, on in names:
            tf, tv = T["fit"][nm], T["val"][nm]
            if swap is not None:
                tf = torch.where(swap[0][:, None], T["fit"][on], tf); tv = torch.where(swap[1][:, None], T["val"][on], tv)
            p = rf.solve(tf, tv).predict(Hs["test"])
            out.append(R2S(sel(p), sel(T["test"][nm])))
        return float(np.mean(out))
    cat_ = lambda s, a, b: torch.cat([T[s][a], T[s][b]], 1) @ Pc
    sum_ = lambda s: (T[s]["fig"] + T[s]["gnd"]) @ Ps
    ref_sem = {s: cat_(s, "fig", "gnd") for s in H}; ref_sum = {s: sum_(s) for s in H}; ref_pos = {s: cat_(s, "first", "second") for s in H}
    sem_n, pos_n = (("fig", "gnd"), ("gnd", "fig")), (("first", "second"), ("second", "first"))
    rec = rec_of(H, sem_n)
    rs, rsem = rec_of(ref_sum, sem_n), rec_of(ref_sem, sem_n)
    rpos, rposref = rec_of(H, pos_n), rec_of(ref_pos, pos_n)
    r5 = np.random.default_rng(5400 + seed)
    sw = (torch.tensor(r5.random(len(H["fit"])) < .5, device=H["fit"].device), torch.tensor(r5.random(len(H["val"])) < .5, device=H["fit"].device))
    rsh = rec_of(H, sem_n, swap=sw)
    out = dict(rec=rec, ref_sem=rsem, ref_sum=rs, rec_pos=rpos, ref_pos=rposref, rec_shuf=rsh,
               kappa_sem=(rec - rs) / (rsem - rs), kappa_pos=(rpos - rs) / (rposref - rs), kappa_shuf=(rec - rsh) / (rsem - rsh))
    if mlp:
        m = np.mean([mlp_r2(H["fit"], T["fit"][nm], H["val"], T["val"][nm], H["test"], T["test"][nm]) for nm, _ in sem_n])
        out["rec_mlp"] = float(m); out["mlp_gap"] = float(m - rec)
    return out


def S5_sets(ctx, fmt, rng, grp, n_fit=3000, n_val=600, n_test=1000):
    """fit on P_train + P_probe wholes (both phrasings alternate), validate on P_val, score on P_test."""
    P = PA(ctx, fmt)
    pool_fit = np.concatenate([P["train"], P["probe"]])
    def mk(pool, n, phr_alt):
        ia, ib = pairs_idx(rng, len(pool), len(pool), n, True)
        gg = dict(grp)
        if fmt == "L" and "phr" not in gg:
            pass
        return pool[ia], pool[ib]
    out = {}
    for sp, pool, n in (("fit", pool_fit, n_fit), ("val", P["val"], n_val), ("test", P["test"], n_test)):
        f, g = mk(pool, n, True)
        if fmt == "L" and "phr" not in grp:   # both phrasings alternate
            bs = [wholes(ctx, fmt, rng, f[i::2], g[i::2], dict(phr=i), pool=pool) for i in (0, 1)]
            out[sp] = R.cat(bs)
        else:
            out[sp] = wholes(ctx, fmt, rng, f, g, grp, pool=pool)
    return out


def track_S5(ctx, fmt, sysm, rng, rand_sysm=None, groups=None):
    out = {}
    for gn, grp in (groups or ([("all", {})] if fmt == "L" else GROUPS[fmt])):
        sets = S5_sets(ctx, fmt, rng, grp)
        T = {s: dict(fig=b["Pfig"], gnd=b["Pgnd"], first=b["Pfirst"], second=b["Psecond"]) for s, b in sets.items()}
        H = {s: states(sysm, b) for s, b in sets.items()}
        res = kappas(H, T, fmt)
        if fmt == "L":
            for pn, pv in (("canon", 0), ("conv", 1)):
                m = torch.tensor(sets["test"]["phr"] == pv, device=H["test"].device)
                res[f"kappa_sem_{pn}"] = kappas(H, T, fmt, mlp=False, rows_t=m)["kappa_sem"]
        if rand_sysm is not None:
            Hr = {s: states(rand_sysm, b) for s, b in sets.items()}
            res["random_weights_kappa_sem"] = kappas(Hr, T, fmt, mlp=False)["kappa_sem"]
        out[gn] = res
    return out


# ---------------------------------------------------------------- S3 (L only)
def track_S3(ctx, fmt, sysm, rng, n_fit=2000, n_val=400, n_test=1000):
    assert fmt == "L"
    P = PA(ctx, fmt)
    def mk(split, n, phr, held):
        ia, ib = pairs_idx(rng, len(P[split]), len(P[split]), n, True)
        return wholes(ctx, fmt, rng, P[split][ia], P[split][ib], dict(phr=phr), held=held, pool=P[split])
    bf, bv = mk("probe", n_fit, 0, False), mk("val", n_val, 0, False)
    Hf, Hv = states(sysm, bf), states(sysm, bv)
    pr = Ridge(Hf, Hv).solve(bf["Pfig"], bv["Pfig"])
    out = {}
    for tag, phr, held in (("canon_seen", 0, False), ("conv_seen", 1, False), ("canon_heldout", 0, True), ("conv_heldout", 1, True)):
        b = mk("test", n_test, phr, held)
        p = pr.predict(states(sysm, b))
        a = acc(sysm, b)
        out[tag] = dict(role_transfer=role_acc(p, b["Pfig"], b["Pgnd"]), r2_fig=R2S(p, b["Pfig"]), ans_fig=a["fig"], ans_gnd=a["gnd"], ans=a["acc"])
    return out


# ---------------------------------------------------------------- S4
def track_S4(ctx, fmt, sysm, btrain, rng, steps=500, n_stage=1000, replay=0.1, n_eval=900):
    """4 stages x 8 P_add parts; native update (assigner CE for R1, end-to-end MSE for R2); plain or 10% replay."""
    P = PA(ctx, fmt); PT, PAd = P["train"], P["add"]
    def w_eval(pr):
        sel = pr[rng.integers(0, len(pr), n_eval)]
        return wholes(ctx, fmt, rng, PT[sel[:, 0]], PT[sel[:, 1]], None, pool=PT)
    bW = w_eval(ctx["pairs"][1])
    def add_eval(k):
        ia = rng.integers(0, 8 * k, n_eval); old = PAd[:8 * k]; pool = np.concatenate([PT, old])
        ib = rng.integers(0, len(pool), n_eval); bad = np.all(pool[ib] == old[ia], axis=tuple(range(1, pool.ndim))); ib = np.where(bad, (ib + 1) % len(pool), ib)
        h = n_eval // 2
        return wholes(ctx, fmt, rng, np.concatenate([old[ia[:h]], pool[ib[h:]]]), np.concatenate([pool[ib[:h]], old[ia[h:]]]), None, pool=pool)
    out = {}
    for mode in ("plain", "replay"):
        s = copy.deepcopy(sysm); s.train()
        for p in s.parameters():
            p.requires_grad_(p.requires_grad)
        before = acc(s, bW)["acc"]; hist = []
        for k in range(1, 5):
            old = PAd[:8 * k]; pool = np.concatenate([PT, old])
            ia = rng.integers(0, 8 * k, n_stage); ib = rng.integers(0, len(pool), n_stage)
            bad = np.all(pool[ib] == old[ia], axis=tuple(range(1, pool.ndim))); ib = np.where(bad, (ib + 1) % len(pool), ib)
            h = n_stage // 2
            bs = wholes(ctx, fmt, rng, np.concatenate([old[ia[:h]], pool[ib[h:]]]), np.concatenate([pool[ib[:h]], old[ia[h:]]]), None, pool=pool)
            if mode == "replay":
                nr = int(round(n_stage * replay / (1 - replay)))
                bs = R.cat([bs, R.sub(btrain, torch.randperm(btrain["n"], device=btrain["fig"].device)[:nr])])
            R.train(s, bs, steps, bs=64, lr=5e-4, seed=100 + k)
            s.eval()
            hist.append(dict(stage=k, old_W=acc(s, bW)["acc"], added=acc(s, add_eval(k))["acc"]))
        out[mode] = dict(W_before=before, W_after=hist[-1]["old_W"], drop=before - hist[-1]["old_W"], added_after=hist[-1]["added"], stages=hist)
    return out
