"""E61 summary: SANA's three measures next to PixArt-Sigma / Lumina rows quoted from the existing results.
Reads (never recomputes) results/e30/agg_kappa.csv and results/e34/agg_kappa.csv for PixArt/Lumina kappa rows, and averages the
existing results/e30/*_classifier_*.json for their classifier choices; SANA from results/e61/{e30,e34}.  Writes results/e61/summary.txt + summary.json."""
import glob, json, os
import numpy as np, pandas as pd

R = "/coc/flash10/ksingara3/compositionality-theory/experiments/results"
OUT = f"{R}/e61"
L, J = [], {}


def p(s=""):
    print(s); L.append(s)


def kap30(d, name):
    t = pd.read_csv(f"{d}/agg_kappa.csv")
    t = t[(t.name == name) & (t.rel == "ALL") & (t.codes == "own") & (t.source.isin(["trained", "random"]))]
    o = {}
    for _, r in t.iterrows():
        o[f"{r.source}_{r.pool}"] = dict(kappa=float(r.kappa), sem=None if pd.isna(r.get("kappa_sem")) else float(r.kappa_sem), layer=r.layer, code=r.code, n_seeds=int(r.n_seeds), ref_sum=float(r.ref_sum))
    return o


def kap34(d, name):
    t = pd.read_csv(f"{d}/agg_kappa.csv")
    t = t[t.model == name]
    o = {}
    for _, r in t.iterrows():
        o[f"{r.cond}_{r.readout}"] = dict(kappa=float(r.kappa), sd=float(r.kappa_sd), role_acc=float(r.role_acc), layer=r.layer, n=int(r.n))
    return o


def cls(d, name):
    o = {}
    for rel in ("above", "beside"):
        fs = sorted(glob.glob(f"{d}/{name}_classifier_s*_{rel}.json"))
        if not fs:
            continue
        v = [json.load(open(f, encoding="utf-8")) for f in fs]
        o[rel] = {k: dict(mean=float(np.mean([x[k] for x in v])), per_seed=[float(x[k]) for x in v]) for k in ("roles", "identity", "roles_first", "roles_second")}
        o[rel]["n_seeds"] = len(v); o[rel]["n_pairs"] = v[0]["n_pairs"]; o[rel]["n_t"] = v[0]["n_t"]
    return o


rows = {}
for nm, name, d30, d34 in (("PixArt-Sigma", "pixart", f"{R}/e30", f"{R}/e34"), ("Lumina", "lumina", f"{R}/e30", f"{R}/e34"),
                           ("SANA", "sana", f"{R}/e61/e30", f"{R}/e61/e34")):
    rows[nm] = dict(k30=kap30(d30, name), k34=kap34(d34, name), cl512=cls(d30, name), cl1024=cls(d30, name + "-1024"),
                    source=("quoted from existing results/e30, results/e34" if nm != "SANA" else "new, results/e61"))
J["rows"] = rows
f = lambda x: "  --  " if x is None else f"{x:6.3f}"
p("E61 SANA vs PixArt-Sigma and Lumina (512 px states; kappa on fresh photographs, layer/timestep/code chosen on validation; mean over seeds 0,1,2)")
p("PixArt-Sigma and Lumina rows are quoted from results/e30/agg_kappa.csv, results/e34/agg_kappa.csv and the existing classifier JSONs; SANA is new.")
p()
p("1. Quadrant kappa (E30 / E8grid protocol; relations above, beside, overlap pooled = ALL).  G = four quadrants, M = whole-map mean")
p(f"{'model':14s} {'trained G':>9s} {'sem':>6s} {'trained M':>9s} {'sem':>6s} {'random G':>9s} {'sem':>6s} {'random M':>9s} {'sem':>6s}   layer/code of trained G")
for nm, r in rows.items():
    k = r["k30"]; g = lambda key, fld: (k.get(key) or {}).get(fld)
    p(f"{nm:14s} {f(g('trained_G','kappa'))} {f(g('trained_G','sem'))} {f(g('trained_M','kappa'))} {f(g('trained_M','sem'))} "
      f"{f(g('random_G','kappa'))} {f(g('random_G','sem'))} {f(g('random_M','kappa'))} {f(g('random_M','sem'))}   {g('trained_G','layer')} {g('trained_G','code')}")
p()
p("2. Moved photographs (E34 protocol; 64 px photographs at random positions on one row, left one = figure; mean over seeds, sd in brackets)")
p(f"{'model':14s} {'rand G2':>8s} {'sd':>6s} {'rand M':>8s} {'sd':>6s} {'rand OBJs':>9s} {'rand OBJr':>9s} {'role acc G2':>11s}   {'fixed G2':>8s} {'fixed M':>8s} {'fixed OBJs':>10s} {'fixed OBJr':>10s}")
for nm, r in rows.items():
    k = r["k34"]; g = lambda key, fld="kappa": (k.get(key) or {}).get(fld)
    p(f"{nm:14s} {f(g('rand_G2'))} {f(g('rand_G2','sd'))} {f(g('rand_M'))} {f(g('rand_M','sd'))} {f(g('rand_OBJs')):>9s} {f(g('rand_OBJr')):>9s} {f(g('rand_G2','role_acc')):>11s}   "
      f"{f(g('fixed_G2'))} {f(g('fixed_M'))} {f(g('fixed_OBJs')):>10s} {f(g('fixed_OBJr')):>10s}")
p()
p("3. Diffusion classifier: P(correct caption has lower denoising error than the wrong-object caption) = 'wrong object'; vs the swapped-place caption = 'swapped'.")
p("   25 timesteps 50..950, 400 pairs per relation, same captions/noise/seeds; mean over seeds (per-seed values in brackets).  chance .5")
for tag, key in (("512 px", "cl512"), ("1,024 px", "cl1024")):
    p(f" {tag}")
    p(f"  {'model':14s} {'rel':8s} {'wrong object':>12s} {'swapped':>8s}  per-seed wrong / swapped")
    for nm, r in rows.items():
        for rel, c in r[key].items():
            p(f"  {nm:14s} {rel:8s} {c['identity']['mean']:12.3f} {c['roles']['mean']:8.3f}  "
              f"{[round(x,3) for x in c['identity']['per_seed']]} / {[round(x,3) for x in c['roles']['per_seed']]}  (n_seeds {c['n_seeds']})")
txt = "\n".join(L)
open(f"{OUT}/summary.txt", "w", encoding="utf-8").write(txt + "\n")
json.dump(J, open(f"{OUT}/summary.json", "w", encoding="utf-8"), indent=1)
