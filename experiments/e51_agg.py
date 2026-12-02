"""Aggregate E51 (SCAN add-jump): per model and seed table, Spearman rho(kappa, reach), gain over baseline."""
import glob, json, os
import numpy as np
from scipy.stats import spearmanr

R = "results/e51"
rows = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(f"{R}/*_s*.json"))]
order = {"base": 0, "tpr": 1, "aux": 2}
rows.sort(key=lambda r: (order[r["kind"]], r["seed"]))
L = ["E51 SCAN add-jump (test subset 2000 compositions; exact match). ID = held-out 1000 training commands (main run).",
     f"{'type':5s} {'seed':>4s} {'ID':>6s} {'ep':>3s} {'kappa':>7s} {'R2m':>6s} {'R2cat':>6s} {'R2sum':>6s} {'reach1':>7s} {'reach4':>7s} {'std_ID':>7s} {'std_test':>8s}"]
for r in rows:
    L.append(f"{r['kind']:5s} {r['seed']:4d} {r['id_exact']:6.3f} {r['epochs']:3d} {r['kappa']:7.3f} {r['r2_model']:6.3f} {r['r2_concat']:6.3f} {r['r2_sum']:6.3f} "
             f"{r['reach_k1']:7.3f} {r['reach_k4']:7.3f} {r['std_id']:7.3f} {r['std_test']:8.3f}")
S = {"n_runs": len(rows), "rows": rows, "per_type": {}, "rho": {}}
L.append("\nper type (mean +- sd over seeds)")
for k in order:
    q = [r for r in rows if r["kind"] == k]
    if not q: continue
    f = lambda key: (float(np.mean([r[key] for r in q])), float(np.std([r[key] for r in q], ddof=1)) if len(q) > 1 else float("nan"))
    S["per_type"][k] = {key: f(key) for key in ("id_exact", "kappa", "reach_k1", "reach_k4", "std_test")}
    L.append(f"{k:5s} n={len(q)} " + " ".join(f"{key}={m:.3f}+-{s:.3f}" for key, (m, s) in S["per_type"][k].items()))
for kk in ("reach_k1", "reach_k4"):
    x = [r["kappa"] for r in rows]; y = [r[kk] for r in rows]
    rho, p = spearmanr(x, y); S["rho"][kk] = dict(rho=float(rho), p=float(p), n=len(rows))
    L.append(f"Spearman rho(kappa, {kk}) over models x seeds = {rho:.3f} (p={p:.3g}, n={len(rows)})")
if "base" in S["per_type"] and len(S["per_type"]) > 1:
    top = max(S["per_type"], key=lambda k: S["per_type"][k]["kappa"][0])
    S["highest_kappa_type"] = top
    for kk in ("reach_k1", "reach_k4"):
        g = S["per_type"][top][kk][0] - S["per_type"]["base"][kk][0]
        S[f"gain_{kk}"] = g
        L.append(f"highest-kappa type = {top}; gain over base in {kk} = {g:+.3f}")
    ok = min(r["id_exact"] for r in rows) >= 0.95
    L.append(f"matched ID: min ID over all runs = {min(r['id_exact'] for r in rows):.3f} (>=0.95: {ok})")
    S["all_id_ge_095"] = bool(ok)
    pred_rho = all(S["rho"][kk]["rho"] >= 0.7 for kk in S["rho"]); pred_gain = all(S[f"gain_{kk}"] >= 0.3 for kk in ("reach_k1", "reach_k4"))
    S["prediction_rho_ge_0.7"] = bool(pred_rho); S["prediction_gain_ge_0.3"] = bool(pred_gain)
    L.append(f"PREDICTION rho>=0.7 at k=1 and 4: {pred_rho}; gain>=0.3 at k=1 and 4: {pred_gain}")
os.makedirs(R, exist_ok=True)
open(f"{R}/summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(S, open(f"{R}/summary.json", "w", encoding="utf-8"), indent=1)
print("\n".join(L))
