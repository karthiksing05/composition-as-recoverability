"""E53(c): (1) cluster bootstrap over models, then prompts, of the transfer-accuracy correlation of the paper (r over 7 models x 4
prompts, fig_story.prompts(): x = answer accuracy, y = xfer_role_conv at the E11 layer/code); leave-one-model-out range.
(2) permutation tests for the Spearman rho of every group in notes/audit/E47_table.csv (exact over all n! permutations when
n <= 8, else 200000 random ones; two-sided and one-sided "rho >= observed"), and a family-level stratified test
(statistic = mean of the within-group rho, permutations within groups)."""
import glob, itertools, json
import numpy as np
import pandas as pd

rs = np.random.default_rng(53)
# ---------------------------------------------------------------- (1)
def jsons(d):
    out = []
    for f in glob.glob(f"results/{d}/*.json"):
        r = json.load(open(f, encoding="utf-8"))
        out += r if isinstance(r, list) else [r]
    return out
def short(df):
    for pre in ("EleutherAI/", "allenai/", "microsoft/", "Qwen/"):
        df["model"] = df.model.str.replace(pre, "")
    return df
E11 = {"phi-4": ("L30", "phrase"), "Qwen3-8B": ("L27", "carrier"), "OLMo-2-1124-13B": ("L30", "phrase"),
       "OLMo-2-1124-7B": ("L16", "carrier"), "gpt2-large": ("L18", "carrier"), "pythia-1.4b": ("L12", "carrier"), "pythia-12b": ("L18", "carrier")}
MEANING = ("phi-4", "Qwen3-8B", "OLMo-2-1124-13B", "OLMo-2-1124-7B")
e9 = pd.read_csv("results/agg_r8_e9.csv", index_col=0)
e16 = short(pd.DataFrame(jsons("e16")))
pts = {}
for (m, v), g in e16.groupby(["model", "variant"]):
    gg = g[(g.layer == E11[m][0]) & (g.code == E11[m][1])]
    pts[m, v] = (gg.choice.mean(), gg.xfer_role_conv.mean())
e11 = short(pd.DataFrame(jsons("e11"))); e11 = e11[(e11.system == "model") & (e11.state == "query")]
for m, (l, c) in E11.items():
    pts[m, "main"] = (e9.loc[m, "choice"], e11[(e11.model == m) & (e11.layer == l) & (e11.code == c)].xfer_role_conv.mean())
models = sorted(E11)
prompts = sorted({v for _, v in pts})
A = np.array([[pts[m, v][0] for v in prompts] for m in models]); T = np.array([[pts[m, v][1] for v in prompts] for m in models])
pear = lambda a, t: np.corrcoef(a, t)[0, 1] if a.std() > 0 and t.std() > 0 else np.nan
L = []
r_all = pear(A.ravel(), T.ravel())
mi = [i for i, m in enumerate(models) if m in MEANING]
r_mean = pear(A[mi].ravel(), T[mi].ravel())
L.append(f"(1) transfer vs answer accuracy: {len(models)} models x {len(prompts)} prompts {prompts}; r = {r_all:.4f} (paper 0.94); within meaning models {r_mean:.4f} (paper 0.96)")
B = 20000
rb = []
for _ in range(B):
    ms = rs.integers(0, len(models), len(models))
    a, t = [], []
    for i in ms:
        ps = rs.integers(0, len(prompts), len(prompts))   # resample prompts within each drawn model
        a += list(A[i, ps]); t += list(T[i, ps])
    r = pear(np.array(a), np.array(t))
    if not np.isnan(r):
        rb.append(r)
rb = np.array(rb)
L.append(f"    cluster bootstrap (models, then prompts within model; {B} draws, {len(rb)} defined): median {np.median(rb):.3f}, 95% percentile CI [{np.percentile(rb, 2.5):.3f}, {np.percentile(rb, 97.5):.3f}], P(r > 0.8) = {(rb > 0.8).mean():.3f}")
rm = []
for _ in range(B):   # models only
    ms = rs.integers(0, len(models), len(models))
    r = pear(A[ms].ravel(), T[ms].ravel())
    if not np.isnan(r):
        rm.append(r)
rm = np.array(rm)
L.append(f"    bootstrap over models only: 95% CI [{np.percentile(rm, 2.5):.3f}, {np.percentile(rm, 97.5):.3f}]")
loo = {m: pear(np.delete(A, i, 0).ravel(), np.delete(T, i, 0).ravel()) for i, m in enumerate(models)}
L.append("    leave-one-model-out r: " + ", ".join(f"-{m} {v:.3f}" for m, v in loo.items()) + f"  (range {min(loo.values()):.3f} to {max(loo.values()):.3f})")
lop = {v: pear(np.delete(A, j, 1).ravel(), np.delete(T, j, 1).ravel()) for j, v in enumerate(prompts)}
L.append("    leave-one-prompt-out r: " + ", ".join(f"-{m} {v:.3f}" for m, v in lop.items()))
# model-mean level (7 points)
am, tm = A.mean(1), T.mean(1)
L.append(f"    model-level (7 prompt-averaged points): r = {pear(am, tm):.3f}")
perm = np.array([pear(A.ravel(), T.ravel()[rs.permutation(T.size)]) for _ in range(20000)])
L.append(f"    permutation null (shuffle y over the 28 points): p(r >= obs) = {(perm >= r_all).mean():.4f}; cluster-permutation (shuffle model labels of transfer rows as blocks): ")
pm = []
for _ in range(20000):
    pi = rs.permutation(len(models)); pm.append(pear(A.ravel(), T[pi].ravel()))
pm = np.array(pm)
L.append(f"        block permutation over models: p(r >= obs) = {(pm >= r_all - 1e-12).mean():.4f}")
json.dump(dict(r=r_all, r_meaning=r_mean, boot_ci=[float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))], boot_models_only_ci=[float(np.percentile(rm, 2.5)), float(np.percentile(rm, 97.5))],
               loo=loo, lop=lop, points={f"{m}|{v}": list(p) for (m, v), p in pts.items()}), open("results/e53/e16_bootstrap.json", "w"), indent=1)

# ---------------------------------------------------------------- (2)
def rank(x):
    return pd.Series(x).rank(method="average").to_numpy()
def sp(a, b):
    ra, rb_ = rank(a), rank(b)
    return np.corrcoef(ra, rb_)[0, 1] if ra.std() > 0 and rb_.std() > 0 else np.nan
d = pd.read_csv("../notes/audit/E47_table.csv")
L.append("")
L.append("(2) E47 Spearman permutation tests (groups = family, subfamily, condition, effect measure; n >= 3)")
L.append("family | condition | effect | n | rho | p two-sided | p one-sided (rho >= obs) | permutations")
G = {}
rows_out = []
for key, g in d.groupby(["family", "subfamily", "condition", "effect_name"], dropna=False, sort=False):
    n = len(g)
    if n < 3:
        continue
    k, e = g.kappa.to_numpy(float), g.effect.to_numpy(float)
    rho = sp(k, e)
    if np.isnan(rho):
        continue
    rk = rank(k)
    if n <= 8:
        nulls = np.array([sp(k, e[list(p)]) for p in itertools.permutations(range(n))]); how = f"exact {len(nulls)}"
    else:
        nulls = np.array([sp(k, e[rs.permutation(n)]) for _ in range(200000)]); how = "200000 random"
    nulls = nulls[~np.isnan(nulls)]
    p2 = (np.abs(nulls) >= abs(rho) - 1e-12).mean(); p1 = (nulls >= rho - 1e-12).mean()
    G[key] = (k, e, rho)
    L.append(f"{key[0]}{' ('+key[1]+')' if isinstance(key[1], str) and key[1] == 'text encoders' else ''} | {key[2]} | {key[3][:70]} | {n} | {rho:.2f} | {p2:.3f} | {p1:.3f} | {how}")
    rows_out.append(dict(family=key[0], subfamily=key[1], condition=key[2], effect=key[3], n=n, rho=float(rho), p_two=float(p2), p_one=float(p1)))
L.append("")
L.append("family-level stratified permutation (statistic = mean within-group rho over groups with n >= 3; permute effect within each group; 20000 draws)")
fams = {}
for key, (k, e, rho) in G.items():
    fams.setdefault(key[0], []).append((k, e, rho))
for fam, lst in list(fams.items()) + [("ALL families", [x for v in fams.values() for x in v])]:
    obs = np.mean([r for _, _, r in lst])
    null = np.array([np.nanmean([sp(k, e[rs.permutation(len(e))]) for k, e, _ in lst]) for _ in range(20000)])
    L.append(f"{fam}: groups {len(lst)}, mean rho {obs:.3f}, p one-sided {(null >= obs - 1e-12).mean():.4f}, p two-sided {(np.abs(null) >= abs(obs) - 1e-12).mean():.4f}")
    rows_out.append(dict(family=fam, subfamily="stratified", condition="all groups", effect="mean rho", n=len(lst), rho=float(obs), p_two=float((np.abs(null) >= abs(obs) - 1e-12).mean()), p_one=float((null >= obs - 1e-12).mean())))
pd.DataFrame(rows_out).to_csv("results/e53/e47_permutation.csv", index=False)
open("results/e53/stats_summary.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
