"""E53(a): constructed states through the E43 probe protocol (e43_falsifier.Probe, ridge penalty on validation nouns,
same noun list and splits: seed -> shuffle, 165 fit / 40 val / 100 fresh; 3000/600/1000 ordered pairs per relation; both phrasings
alternate; figure = x by meaning; 16-PC whitened part codes fitted on the fitting nouns; fit on both phrasings, score on
fresh nouns, canonical and converse separately).  No LM: e(noun) = fixed Gaussian vector (D = 256), e(relation word) = fixed
Gaussian vector per (relation, phrasing).  States:
  copy      [e(x1); e(rel); e(x2)]        x1, x2 in order of mention (an explicit copy of the sentence)
  canon     [e(fig); e(gnd)]              canonical order (= ref_sem)
  tensor    r_fig (x) e(fig) + r_gnd (x) e(gnd)   role-by-meaning tensor binding, r = random 4-vectors
  tensor_pos p1 (x) e(x1) + p2 (x) e(x2)  binding by position of mention (= ref_pos up to rotation)
  sum       e(x1) + e(x2)                 (= ref_sum)
kappa_sem = (rec - rec_sum) / (rec_sem - rec_sum) on converse sentences, with rec_sem and rec_sum the E43 references computed
on the same sentences.  Also kappa against a shuffled-role reference (labels of fit/val wholes swapped within each whole)."""
import json, sys
import numpy as np
import torch
import e43_falsifier as F
import e4_pretrained as E
from e7_roles import PAIRS

D, DR = 256, 4
out = []
for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    nouns = list(dict.fromkeys(E.NOUNS)); rng.shuffle(nouns)
    fit_n, val_n, fr_n = nouns[:E.N_FIT], nouns[E.N_FIT:E.N_FIT + E.N_VAL], nouns[E.N_FIT + E.N_VAL:E.N_FIT + E.N_VAL + E.N_FRESH]
    idx = {x: i for i, x in enumerate(nouns)}
    g = np.random.default_rng(1000 + seed)
    Praw = g.standard_normal((len(nouns), D))
    pca = list(range(E.N_FIT))
    pmu = Praw[pca].mean(0)
    _, sv, Vt = np.linalg.svd(Praw[pca] - pmu, full_matrices=False)
    T = (Praw - pmu) @ Vt[:E.K_PCA].T / (sv[:E.K_PCA] / np.sqrt(len(pca)))
    rfig, rgnd, p1, p2 = (v / np.linalg.norm(v) for v in (g.standard_normal(DR) for _ in range(4)))  # unit norm: ridge treats the two slots alike
    for rel, (canon, conv) in PAIRS.items():
        erel = {0: g.standard_normal(D), 1: g.standard_normal(D)}
        def sample(ns, k):
            prs = [(x, y) for x in ns for y in ns if x != y]
            return [prs[i] for i in rng.choice(len(prs), min(k, len(prs)), replace=False)]
        fitp, valp, frp = sample(fit_n, 3000), sample(val_n, 600), sample(fr_n, 1000)
        meta = [(sp, i % 2, x, y) for sp, prs in (("fit", fitp), ("val", valp), ("fresh", frp)) for i, (x, y) in enumerate(prs)]
        sp = np.array([m[0] for m in meta]); ph = np.array([m[1] for m in meta])
        fig = [m[2] for m in meta]; gnd = [m[3] for m in meta]
        first = [f if p == 0 else gg for f, gg, p in zip(fig, gnd, ph)]; second = [gg if p == 0 else f for f, gg, p in zip(fig, gnd, ph)]
        E1, E2 = Praw[[idx[x] for x in first]], Praw[[idx[x] for x in second]]
        Ef, Eg = Praw[[idx[x] for x in fig]], Praw[[idx[x] for x in gnd]]
        ER = np.stack([erel[p] for p in ph])
        states = {"copy": np.c_[E1, ER, E2], "canon": np.c_[Ef, Eg],
                  "tensor": (rfig[None, :, None] * Ef[:, None, :] + rgnd[None, :, None] * Eg[:, None, :]).reshape(len(meta), -1),
                  "tensor_pos": (p1[None, :, None] * E1[:, None, :] + p2[None, :, None] * E2[:, None, :]).reshape(len(meta), -1),
                  "sum": E1 + E2}
        sel = lambda *c: np.where(np.logical_and.reduce(c))[0]
        Fa, Va, Rc, Rv = sel(sp == "fit"), sel(sp == "val"), sel(sp == "fresh", ph == 0), sel(sp == "fresh", ph == 1)
        Tt = {"fig": T[[idx[x] for x in fig]], "gnd": T[[idx[x] for x in gnd]]}
        r5 = np.random.default_rng(5300 + seed); mF = r5.random(len(Fa)) < 0.5; mV = r5.random(len(Va)) < 0.5
        res = {}
        for sn, X in states.items():
            X = torch.tensor(X, dtype=torch.float32)
            pr = F.Probe(X, Fa, Va, "cpu")
            for tn, on in (("fig", "gnd"), ("gnd", "fig")):
                for tag, (tf, tv) in (("true", (Tt[tn][Fa], Tt[tn][Va])),
                                      ("shuf", (np.where(mF[:, None], Tt[on][Fa], Tt[tn][Fa]), np.where(mV[:, None], Tt[on][Va], Tt[tn][Va])))):
                    sol = pr.solve(tf, tv)
                    for k, R in (("can", Rc), ("conv", Rv)):
                        res[sn, tn, k, tag] = F.score(pr.predict(X, R, sol), Tt[tn][R], Tt[on][R])
        for tn in ("fig", "gnd"):
            for k in ("can", "conv"):
                rs, rsem = res["sum", tn, k, "true"][0], res["canon", tn, k, "true"][0]
                for sn in states:
                    rec, role = res[sn, tn, k, "true"]
                    rsh = res[sn, tn, k, "shuf"][0]
                    out.append(dict(seed=seed, rel=rel, state=sn, target=tn, phrasing=k, rec=rec, role_acc=role, ref_sum=rs, ref_sem=rsem,
                                    kappa_sem=(rec - rs) / (rsem - rs), rec_shuf=rsh, kappa_shuf=(rec - rsh) / (rsem - rsh)))
        print(seed, rel, {s: round(res[s, "fig", "conv", "true"][1], 3) for s in states}, flush=True)
json.dump(out, open("results/e53/constructed_rows.json", "w"))
import pandas as pd
d = pd.DataFrame(out)
t = d[d.phrasing == "conv"].groupby("state")[["role_acc", "rec", "kappa_sem", "kappa_shuf", "rec_shuf"]].agg(["mean", "std"]).round(3)
tc = d[d.phrasing == "can"].groupby("state")[["role_acc", "kappa_sem"]].mean().round(3)
lines = ["E53(a) constructed states through the E43 probe protocol (mean over 3 seeds x 5 relations x fig/gnd targets; sd over those 30 cells)",
         "converse sentences:", t.to_string(), "canonical sentences:", tc.to_string(),
         "reference rec: ref_sum %.3f  ref_sem %.3f (converse, mean)" % (d[d.phrasing == 'conv'].ref_sum.mean(), d[d.phrasing == 'conv'].ref_sem.mean())]
open("results/e53/constructed_summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
