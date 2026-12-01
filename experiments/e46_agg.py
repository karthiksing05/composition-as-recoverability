"""E46 aggregation: table of every network and seed, Spearman rho(kappa, T) and rho(benchmark, T) per test.
Fits use the networks that pass the benchmark (own decoder R^2 >= 0.9 on new pairings of the training glyphs);
the all-network version is reported beside it.  Usage: python e46_agg.py [results/e46]"""
import glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr

d = sys.argv[1] if len(sys.argv) > 1 else "results/e46"
rows = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(d, "*_s*.json")))]
rows.sort(key=lambda r: (r["type"], r["seed"]))
tests = ["T1_k1", "T1_k4", "T1_k16", "T2_old", "T2_added", "T3", "T4"]
extra = ["T2_old_written", "T2_role1", "T2_role2", "T2_newnew", "T3_role1_half", "T3_role2_half", "T3_noedit"]
out, js = [], {"rows": rows}
P = out.append
P(f"E46: {len(rows)} networks ({sum(r['pass'] for r in rows)} pass the benchmark >= 0.9)")
cols = ["type", "seed", "steps", "bench", "strong", "kappa", "T1_k1", "T1_k4", "T1_k16", "T2_old", "T2_added", "T3", "T4", "pass"]
P("\t".join(cols))
for r in rows:
    P("\t".join(str(r[c]) if c in ("type", "seed", "steps", "pass") else f"{r[c]:.3f}" for c in cols))
P("\nextra columns (not registered tests): " + ", ".join(extra))
P("\t".join(["type", "seed"] + extra))
for r in rows:
    P("\t".join([r["type"], str(r["seed"])] + [f"{r[c]:.3f}" for c in extra]))


def rho(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y)[0])


for label, sel in (("PASSING networks (registered fit set)", [r for r in rows if r["pass"]]), ("ALL networks (supplementary)", rows)):
    P(f"\n== {label}: n = {len(sel)}")
    if sel:
        b = np.array([r["bench"] for r in sel])
        P(f"benchmark span: min {b.min():.3f} max {b.max():.3f} range {b.max() - b.min():.3f}; kappa range {min(r['kappa'] for r in sel):.3f} .. {max(r['kappa'] for r in sel):.3f}")
    P("test\trho(kappa,T)\trho(bench,T)\tn")
    res = {}
    for t in tests + extra:
        x = [r["kappa"] for r in sel]; bb = [r["bench"] for r in sel]; y = [r[t] for r in sel]
        res[t] = dict(rho_kappa=rho(x, y), rho_bench=rho(bb, y), n=len(sel))
        P(f"{t}\t{res[t]['rho_kappa']:.3f}\t{res[t]['rho_bench']:.3f}\t{len(sel)}")
    key = "passing" if sel and all(r["pass"] for r in sel) else "all"
    js[key] = res
    if key == "passing":
        P("\nregistered predictions (T1-T4; T1 at each k; T2 on old-pair R^2):")
        for t in ["T1_k1", "T1_k4", "T1_k16", "T2_old", "T3", "T4"]:
            r_ = res[t]
            P(f"{t}: rho_kappa >= 0.7 {'HELD' if r_['rho_kappa'] >= 0.7 else 'FAILED'}; rho_kappa < 0.5 {'(kappa does not predict)' if r_['rho_kappa'] < 0.5 else 'no'}; "
              f"rho_bench < rho_kappa {'HELD' if r_['rho_bench'] < r_['rho_kappa'] else 'FAILED'}")
        P(f"benchmark spans <= 0.1: {'HELD' if sel and (max(r['bench'] for r in sel) - min(r['bench'] for r in sel)) <= 0.1 else 'FAILED'}")
        P(f"T2_added (reported beside T2_old): rho_kappa {res['T2_added']['rho_kappa']:.3f}, rho_bench {res['T2_added']['rho_bench']:.3f}")
P("\nper-type means (all networks)")
for t in sorted({r["type"] for r in rows}):
    s = [r for r in rows if r["type"] == t]
    P(t + "\t" + "\t".join(f"{c}={np.mean([r[c] for r in s]):.3f}" for c in ["bench", "kappa"] + tests) + f"\tpass={sum(r['pass'] for r in s)}/{len(s)}")
# ---------------- amendment (PLAN_R10 "E46 amendment"): reported separately from the original registration ----------------
from scipy.stats import rankdata
da = d + "_amend"
P("\n\n######## AMENDMENT (new kappa levers at m = 64, T5, partial rho controlling for m) ########")
new = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(da, "*_s?.json")))]
t5o = {(r["type"], r["seed"]): r for r in (json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(da, "*_t5only.json"))))}
new.sort(key=lambda r: (r["type"], r["seed"]))
t5c = ["T5", "T5_same_k4", "T5_same_k16", "T5_role_k4", "T5_role_k16"]
P(f"identity check of retrained original arms (T5-only runs) against the original runs: bench / kappa differences")
orig_all = []
for r in rows:
    q = t5o.get((r["type"], r["seed"]))
    if q is None:
        continue
    P(f"  {r['type']} s{r['seed']}: bench {r['bench']:.4f} vs {q['bench']:.4f}, kappa {r['kappa']:.4f} vs {q['kappa']:.4f}, steps {r['steps']} vs {q['steps']}")
    orig_all.append(dict(r, **{c: q[c] for c in t5c}, t5_kappa=q["kappa"], t5_bench=q["bench"]))
arms = orig_all + new
js["amend_rows"] = new
js["orig_with_t5"] = orig_all
P(f"\nnew arms: {len(new)} networks ({sum(r['pass'] for r in new)} pass)")
cols2 = ["type", "seed", "steps", "bench", "kappa", "T1_k1", "T1_k4", "T1_k16", "T2_old", "T2_added", "T3", "T4", "T5", "T5_same_k16", "T5_role_k16", "pass"]
P("\t".join(cols2))
for r in new:
    P("\t".join(str(r[c]) if c in ("type", "seed", "steps", "pass") else f"{r[c]:.3f}" for c in cols2))
P("\nT5 for original arms (retrained, same seeds; T5 values from the T5-only runs)")
P("type\tseed\tbench\tkappa\tT5\tT5_same_k4\tT5_same_k16\tT5_role_k4\tT5_role_k16")
for r in orig_all:
    P("\t".join([r["type"], str(r["seed"]), f"{r['bench']:.3f}", f"{r['kappa']:.3f}"] + [f"{r[c]:.3f}" for c in t5c]))


def ranks(v):
    return rankdata(np.asarray(v, float))


def partial_rho(x, y, z):
    x, y, z = ranks(x), ranks(y), ranks(z)
    if len(x) < 4 or np.std(z) == 0:
        return rho(x, y)
    Z = np.c_[np.ones_like(z), z]
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


tests5 = ["T1_k1", "T1_k4", "T1_k16", "T2_old", "T2_added", "T3", "T4", "T5"]
js["partial"] = {}
for label, sel in (("PASSING arms, original + new", [r for r in arms if r["pass"]]), ("ALL arms, original + new (supplementary)", arms),
                   ("PASSING new arms only (m = 64, plain Spearman)", [r for r in new if r["pass"]])):
    P(f"\n== {label}: n = {len(sel)}")
    P("test\tpartial rho(kappa,T | m)\tspearman rho(kappa,T)\tspearman rho(bench,T)\tn")
    res = {}
    for t in tests5:
        ss = [r for r in sel if t in r]
        res[t] = dict(partial_rho_kappa=partial_rho([r["kappa"] for r in ss], [r[t] for r in ss], [r["m"] for r in ss]) if ss else float("nan"),
                      rho_kappa=rho([r["kappa"] for r in ss], [r[t] for r in ss]), rho_bench=rho([r["bench"] for r in ss], [r[t] for r in ss]), n=len(ss))
        P(f"{t}\t{res[t]['partial_rho_kappa']:.3f}\t{res[t]['rho_kappa']:.3f}\t{res[t]['rho_bench']:.3f}\t{len(ss)}")
    js["partial"][label] = res
    if label.startswith("PASSING arms"):
        P(f"against the thesis for T5 (partial rho < 0.5): {'YES, thesis fails for T5' if res['T5']['partial_rho_kappa'] < 0.5 else 'no'}")
open(os.path.join(d, "summary.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
json.dump(js, open(os.path.join(d, "summary.json"), "w", encoding="utf-8"), indent=1)
print("\n".join(out))
