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


def ichg(sysm, hb, hs, M, r):
    """interchange at rank r; frontier systems supply their own (positions where both states are statement tokens, extra channels kept)."""
    return sysm.interchange(hb, hs, M, r) if hasattr(sysm, "interchange") else interchange(hb, hs, M, r)


def fit_das(sysm, base, src, r, steps=300, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    dim = getattr(sysm, "dim", R.DH)
    ps = [p for p in sysm.parameters() if p.requires_grad]
    for p in ps:
        p.requires_grad_(False)
    lin = nn.Linear(dim, dim, bias=False).to(base["fig"].device)
    lin = nn.utils.parametrizations.orthogonal(lin)
    opt = torch.optim.Adam(lin.parameters(), lr)
    with torch.no_grad():
        hb, hs = sysm.state(base), sysm.state(src)
    for st in range(steps):
        he = ichg(sysm, hb, hs, lin.weight.T, r)
        loss = ((sysm.read(he, 0) - src["Tfig"]) ** 2).mean() + ((sysm.read(he, 1) - base["Tgnd"]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    for p in ps:
        p.requires_grad_(True)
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
    # secondary (not registered): the same fitted operator on SEEN P_train parts, which separates role binding from the new-part floor of S1 at V = 8
    tests_seen = {gn: make_pair_batches(ctx, fmt, rng, "train", n_test, grp) for gn, grp in GROUPS[fmt]}
    for r in ranks:
        M, loss = fit_das(sysm, fb, fs, r)
        Mr, _ = torch.linalg.qr(torch.randn(M.shape[0], M.shape[0], generator=g)); Mr = Mr.to(M.device)
        for gn, grp in GROUPS[fmt]:
            base, src = tests[gn]
            with torch.no_grad():
                hb, hs = sysm.state(base), sysm.state(src)
                e = edit_scores(sysm, base, src, ichg(sysm, hb, hs, M, r))
                c = edit_scores(sysm, base, src, ichg(sysm, hb, hs, Mr, r))
            e["ctrl_fig_to_C"] = c["fig_to_C"]; e["ctrl_gnd_kept"] = c["gnd_kept"]; e["fit_loss"] = loss
            out[f"r{r}/{gn}"] = e
            with torch.no_grad():
                bs_, ss_ = tests_seen[gn]
                es = edit_scores(sysm, bs_, ss_, ichg(sysm, sysm.state(bs_), sysm.state(ss_), M, r))
            out[f"r{r}/{gn}@train"] = es
    # pass = some rank meets fig->C >= .8 and ground kept >= .8 in every group, with the random control <= .1
    ok = {}
    for r in ranks:
        cells = [out[f"r{r}/{gn}"] for gn, _ in GROUPS[fmt]]
        ok[r] = dict(pass_=all(c["fig_to_C"] >= .8 and c["gnd_kept"] >= .8 for c in cells), ctrl_ok=all(c["ctrl_fig_to_C"] <= .1 for c in cells),
                     min_fig_to_C=min(c["fig_to_C"] for c in cells), min_gnd_kept=min(c["gnd_kept"] for c in cells))
    out["summary"] = ok
    out["summary_seen"] = {r: dict(min_fig_to_C=min(out[f"r{r}/{gn}@train"]["fig_to_C"] for gn, _ in GROUPS[fmt]), min_gnd_kept=min(out[f"r{r}/{gn}@train"]["gnd_kept"] for gn, _ in GROUPS[fmt])) for r in ranks}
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
    fn = getattr(sysm, "feat", None) or sysm.state     # frontier: E43 features (part spans, relation token, final token) at the chosen layer
    with torch.no_grad():
        return torch.cat([fn(R.sub(b, torch.arange(i, min(i + bs, b["n"]), device=b["fig"].device))) for i in range(0, b["n"], bs)])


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


# ---------------------------------------------------------------- Amendment A1 status of the S3 held-out-pairing item
A1_STATUS = "/coc/flash10/ksingara3/compositionality-theory/experiments/results/e54/a1_status.json"


def s3_status():
    """'in' (R2 >= 0.8 on held-out (word order, relation) pairings at the A1 re-gate), 'left' (item leaves the benchmark; S3 is then the
    canonical-to-converse transfer on seen templates), or 'pending' (gate not yet run).  Written by e54_gate.py; thresholds untouched."""
    import json, os
    return json.load(open(A1_STATUS)).get("S3_heldout_item", "pending") if os.path.exists(A1_STATUS) else "pending"


def s3_headline(s3):
    """S3 headline value: min over seen cells always; held-out cells counted only while the item is not 'left'."""
    cells = [k for k in s3 if not k.endswith("heldout") or s3_status() != "left"]
    return min(min(s3[k]["role_transfer"], s3[k]["ans"]) for k in cells)


# ---------------------------------------------------------------- S1 at k in {1, 4} (A6: systems whose parameters read part content)
def _s1_score(ctx, fmt, sysm, rng, pn, pool, per=10):
    """accuracy of the answer about the new part in its role, per group, for parts pn (same protocol as track_S1)."""
    out = {}
    for gn, grp in GROUPS[fmt]:
        res = {}
        for role in ("fig", "gnd"):
            ip = np.repeat(np.arange(len(pn)), per); iq = rng.integers(0, len(pool), len(ip))
            bad = np.all(pool[iq] == pn[ip], axis=tuple(range(1, pool.ndim))); iq = np.where(bad, 0, iq)
            p, q = pn[ip], pool[iq]
            b = wholes(ctx, fmt, rng, p if role == "fig" else q, q if role == "fig" else p, grp, pool=pool)
            res[role] = acc(sysm, b)[role]
        out[gn] = res
    return out


def track_S1_adapt(ctx, fmt, sysm, rng, ks=(1, 4), steps=100, lrs=(1e-4, 3e-4, 1e-3), grp=8, seed=0):
    """each group of `grp` parts of P_test enters through k wholes with the part in the figure role (train partners) and a fixed budget
    of `steps` full fine-tune steps; the lr is chosen per k on P_val parts (same protocol); then the part is queried in BOTH roles with
    new partners.  Parts are adapted in separate groups of 8 (a deviation from one adaptation per part, flagged in the results)."""
    PT, Pt, Pv = PA(ctx, fmt)["train"], PA(ctx, fmt)["test"], PA(ctx, fmt)["val"]
    out = {}
    def run(parts, k, lr, tag):
        sc = {}; poolA = None
        for g0 in range(0, len(parts), grp):
            pn = parts[g0:g0 + grp]; pool = np.concatenate([PT, pn]) if tag == "val" else np.concatenate([PT, Pt])
            ip = np.repeat(np.arange(len(pn)), k); iq = rng.integers(0, len(PT), len(ip))
            ad = wholes(ctx, fmt, rng, pn[ip], PT[iq], None, pool=np.concatenate([PT, pn]))
            s = copy.deepcopy(sysm); s.train()
            R.train(s, ad, steps, bs=min(32, ad["n"]), lr=lr, seed=seed + g0)
            s.eval()
            r = _s1_score(ctx, fmt, s, rng, pn, pool)
            for gn, v in r.items():
                for role, x in v.items():
                    sc.setdefault(gn, {}).setdefault(role, []).append(x)
            del s
        return {gn: {role: float(np.mean(x)) for role, x in v.items()} for gn, v in sc.items()}
    for k in ks:
        val = {lr: run(Pv, k, lr, "val") for lr in lrs}
        best = max(lrs, key=lambda lr: np.mean([x for v in val[lr].values() for x in v.values()]))
        res = run(Pt, k, best, "test")
        for gn in res:
            res[gn]["mean"] = (res[gn]["fig"] + res[gn]["gnd"]) / 2
        out[f"k{k}"] = dict(lr=best, steps=steps, val_mean={str(lr): float(np.mean([x for v in val[lr].values() for x in v.values()])) for lr in lrs}, groups=res)
    return out


# ---------------------------------------------------------------- S2 positional patch (L, systems with token positions)
@torch.no_grad()
def track_S2_patch(ctx, fmt, sysm, rng, n_test=600):
    """patch the first-mentioned span's states (layer of S2, 4 positions) with the donor whole's first-mentioned span; the donor is the
    source's first-mentioned part.  Rates: figure answer = donor, ground answer = donor (E43: canonical edits the figure, converse the ground)."""
    assert fmt == "L"
    out = {}
    for gn, grp in GROUPS[fmt]:
        base, src = make_pair_batches(ctx, fmt, rng, "test", n_test, grp)
        hb, hs = sysm.state(base), sysm.state(src)
        sb = (base["span"][:, 0] > 0).float().argmax(1); ss = (src["span"][:, 0] > 0).float().argmax(1)
        h = hb.clone(); ar = torch.arange(len(h), device=h.device); d = sysm.dim
        for k in range(D.NA):
            h[ar, sb + k, :d] = hs[ar, ss + k, :d]
        p0, p1 = sysm.read(h, 0), sysm.read(h, 1)
        pf, pg = p0.reshape(-1, D.NA, D.NV).argmax(-1), p1.reshape(-1, D.NA, D.NV).argmax(-1)
        don = torch.where(src["fig"][:, None] == 0, src["fvals"], src["gvals"])      # the source whole's first-mentioned part
        f = lambda x: float(x.float().mean())
        out[gn] = dict(fig_to_donor=f((pf == don).all(1)), gnd_to_donor=f((pg == don).all(1)),
                       fig_kept=f((pf == base["fvals"]).all(1)), gnd_kept=f((pg == base["gvals"]).all(1)))
    return out
