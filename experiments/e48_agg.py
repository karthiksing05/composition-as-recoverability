"""Aggregate E48 -> results/e48/summary.json, summary.txt.  usage: e48_agg.py [dir]
Registered prediction (PLAN_R10.md, E48): Spearman rho(moved-canvas kappa, VLM moved-canvas role accuracy) >= 0.7 and partial rho
controlling for the k-NN benchmark >= 0.5.  Against: rho < 0.3 or |partial rho| < 0.2."""
import glob, json, sys, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
d = sys.argv[1] if len(sys.argv) > 1 else "/coc/flash10/ksingara3/compositionality-theory/experiments/results/e48"
ORDER = ["clip-224px", "siglip-224px", "dinov2-224px", "in1k-224px", "dinosiglip-384px"]
K, V, KNN = [], [], {}
for f in sorted(glob.glob(f"{d}/*_s[0-9]_kappa.json")):
    K += json.load(open(f, encoding="utf-8"))["rows"]
for f in sorted(glob.glob(f"{d}/*_s[0-9]_vlm.json")):
    V.append(json.load(open(f, encoding="utf-8")))
for f in glob.glob(f"{d}/*_knn.json"):
    j = json.load(open(f, encoding="utf-8")); KNN[j["system"]] = j["knn20_acc"]
kd = pd.DataFrame([{k: v for k, v in r.items() if k != "all_cells"} for r in K])
vd = pd.DataFrame([dict(system=v["system"], seed=v["seed"], n_pairs=v["n_pairs"], **{f"acc_{c}": a for c, a in v["acc"].items()},
                        **{f"acc_{c}_o{i}": a[i] for c, a in v["acc_by_order"].items() for i in (0, 1)}) for v in V])
systems = [s for s in ORDER if s in set(kd.system) & set(vd.system) & set(KNN)]
seeds = sorted(set(kd.seed) & set(vd.seed))


def partial_rho(x, y, z):
    rx, ry, rz = (rankdata(a) for a in (x, y, z))
    def res(a, b):
        A = np.c_[np.ones(len(b)), b]
        return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    return float(np.corrcoef(res(rx, rz), res(ry, rz))[0, 1])


def table(seed_list):
    rows = []
    for s in systems:
        r = dict(system=s, knn=KNN[s])
        for c in ("fixed", "moved", "occ"):
            ks = kd[(kd.system == s) & (kd.cond == c) & (kd.read == "primary") & kd.seed.isin(seed_list)].kappa
            r[f"kappa_{c}"] = float(ks.mean()); r[f"kappa_{c}_sd"] = float(ks.std()) if len(ks) > 1 else None
            if c != "fixed":
                kn = kd[(kd.system == s) & (kd.cond == c) & (kd.read == "native") & kd.seed.isin(seed_list)].kappa
                r[f"kappa_{c}_native"] = float(kn.mean())
            r[f"vlm_{c}"] = float(vd[(vd.system == s) & vd.seed.isin(seed_list)][f"acc_{c}"].mean())
            r[f"vlm_{c}_sd"] = float(vd[(vd.system == s) & vd.seed.isin(seed_list)][f"acc_{c}"].std()) if len(seed_list) > 1 else None
        rows.append(r)
    return pd.DataFrame(rows)


T = table(seeds)


def rhos(T):
    out = {}
    pairs = [("kappa_moved", "vlm_moved", "primary"), ("kappa_moved_native", "vlm_moved", "native-read kappa"),
             ("kappa_occ", "vlm_occ", "occ"), ("kappa_occ_native", "vlm_occ", "occ native-read kappa"), ("kappa_fixed", "vlm_fixed", "fixed")]
    for a, b, tag in pairs:
        r = float(spearmanr(T[a], T[b])[0]); p = partial_rho(T[a].to_numpy(), T[b].to_numpy(), T["knn"].to_numpy())
        out[f"{a}~{b}"] = dict(rho=r, partial_rho_knn=p, n=len(T), tag=tag)
    out["knn~vlm_moved"] = dict(rho=float(spearmanr(T["knn"], T["vlm_moved"])[0]), n=len(T))
    out["knn~kappa_moved"] = dict(rho=float(spearmanr(T["knn"], T["kappa_moved"])[0]), n=len(T))
    return out


R = rhos(T)
per_seed = {int(s): rhos(table([s]))["kappa_moved~vlm_moved"] for s in seeds}
main = R["kappa_moved~vlm_moved"]
held = main["rho"] >= 0.7 and main["partial_rho_knn"] >= 0.5
against = main["rho"] < 0.3 or abs(main["partial_rho_knn"]) < 0.2
verdict = "held" if held else ("against (registered failure condition met)" if against else "not held; neither the support nor the failure condition (in between)")
out = [f"E48 Prismatic VLMs (one LLM vicuna-v1.5-7B, data, recipe; vision backbone varies); seeds {seeds}; mean(sd) over seeds", ""]
hdr = f"{'backbone':18s} {'kNN20':>6s} | {'k_fix':>6s} {'k_mov':>6s} {'k_occ':>6s} | {'VLM_fix':>7s} {'VLM_mov':>7s} {'VLM_occ':>7s} | {'k_mov(nat)':>10s} {'k_occ(nat)':>10s}"
out.append(hdr)
for _, r in T.iterrows():
    out.append(f"{r.system:18s} {r.knn:6.3f} | {r.kappa_fixed:6.3f} {r.kappa_moved:6.3f} {r.kappa_occ:6.3f} | {r.vlm_fixed:7.3f} {r.vlm_moved:7.3f} {r.vlm_occ:7.3f} | {r.kappa_moved_native:10.3f} {r.kappa_occ_native:10.3f}")
out.append("")
out.append("sd over seeds: " + "; ".join(f"{r.system}: kappa moved {r.kappa_moved_sd:.3f}, VLM moved {r.vlm_moved_sd:.3f}" for _, r in T.iterrows()))
out.append("")
for k, v in R.items():
    out.append(f"{k:28s} rho {v['rho']:+.3f}" + (f"  partial rho (control kNN) {v['partial_rho_knn']:+.3f}" if "partial_rho_knn" in v else "") + f"  n={v['n']}")
out.append("per-seed rho(kappa_moved, VLM_moved), partial: " + "; ".join(f"seed {s}: {v['rho']:+.2f}/{v['partial_rho_knn']:+.2f}" for s, v in per_seed.items()))
out.append("")
out.append(f"PREDICTION (rho >= 0.7 and partial >= 0.5): rho {main['rho']:+.3f}, partial {main['partial_rho_knn']:+.3f}, n={main['n']} -> {verdict}")
out.append("n = 5 backbones: |rho| needs >= 0.9 for a one-sided p < .05 in a permutation test; the registered thresholds are not tests of significance.")
summ = dict(table=T.to_dict(orient="records"), rhos=R, per_seed_rho_moved=per_seed, prediction=dict(rho=main["rho"], partial_rho=main["partial_rho_knn"], n=main["n"],
            support_rule="rho>=0.7 and partial>=0.5", against_rule="rho<0.3 or |partial|<0.2", held=bool(held), against=bool(against), verdict=verdict),
            kappa_rows=K, vlm_per_seed=V, knn=KNN)
with open(f"{d}/summary.json", "w", encoding="utf-8") as f:
    json.dump(summ, f, indent=1)
with open(f"{d}/summary.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print("\n".join(out))
