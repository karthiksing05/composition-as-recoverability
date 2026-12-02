"""E53(b): aggregate the shuffled-role floors for E34, E43 and E45 (rerun outputs in results/e53/*_shuf) beside the sum reference,
and check the rerun against the original logged results."""
import glob, json, os
import numpy as np
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
R = "results"
L = []
P = L.append
# ---------------------------------------------------------------- E34
P("=== E34: kappa against the sum reference and against the shuffled-role reference (selection per seed by validation R2, as agg_e34)")
rows = []
for f in sorted(glob.glob(f"{R}/e53/e34_shuf/*_s[0-9].json")):
    rows += [r for r in json.load(open(f, encoding="utf-8")) if r["cond"] != "meta"]
d = pd.DataFrame(rows)
if len(d):
    d["rec_val"] = d[["rec_val_role1", "rec_val_role2"]].mean(1)
    d["rec_fr"] = d[["rec_fresh_role1", "rec_fresh_role2"]].mean(1)
    d["rec_shuf"] = d[["rec_fresh_role1_shuf", "rec_fresh_role2_shuf"]].mean(1)
    d["role_fr"] = d[["role_fresh_role1", "role_fresh_role2"]].mean(1)
    d["role_shuf"] = d[["role_fresh_role1_shuf", "role_fresh_role2_shuf"]].mean(1)
    d["kappa_shuf"] = (d.rec_fr - d.rec_shuf) / (d.ref_concat_mean - d.rec_shuf)
    sel = d.loc[d.groupby(["model", "seed", "cond", "readout"]).rec_val.idxmax()]
    sel.to_csv(f"{R}/e53/e34_floors_per_seed.csv", index=False)
    orig = pd.read_csv(f"{R}/e34/agg_per_seed.csv")
    m = sel.merge(orig, on=["model", "seed", "cond", "readout"], suffixes=("", "_orig"))
    P(f"reproduction vs results/e34/agg_per_seed.csv: {len(m)} of {len(sel)} cells matched; max |kappa - kappa_orig| = {(m.kappa_mean - m.kappa).abs().max():.4f} (same layer/code in {(m.layer == m.layer_orig).mean():.2f} of cells)")
    T = sel.groupby(["model", "cond", "readout"]).agg(kappa_sum=("kappa_mean", "mean"), kappa_shuf=("kappa_shuf", "mean"), ref_sum=("ref_sum_mean", "mean"), rec_shuf=("rec_shuf", "mean"),
                                                    role_acc=("role_fr", "mean"), role_acc_shuf=("role_shuf", "mean"), n=("seed", "nunique")).round(3)
    T.to_csv(f"{R}/e53/e34_floors.csv")
    for rd in ("G2", "OBJr", "M"):
        P(f"readout {rd}:"); P(T.xs(rd, level="readout").to_string())
# ---------------------------------------------------------------- E43
P("\n=== E43: whole probe at the selected (layer, code) per seed, fig+gnd targets, mean over 5 relations and seeds")
rows, repro = [], []
for f in sorted(glob.glob(f"{R}/e53/e43_shuf/*_s[0-9].json")):
    r = json.load(open(f, encoding="utf-8"))
    pr = pd.DataFrame(r["probe_rows"]); sr = pd.DataFrame(r["shuf_rows"])
    for fs in ("whole", "period"):
        li, cn = r["sel_" + fs]
        for tg in ("fig", "gnd"):
            for ph in ("can", "conv"):
                g = lambda s: pr[(pr.layer == li) & (pr.code == cn) & (pr.system == s) & (pr.target == tg)][f"rec_{ph}"].mean()
                s_ = sr[(sr.state == fs) & (sr.target == tg)]
                rec, rsum, rsem, rpos = g(fs), g("ref_sum"), g("ref_sem"), g("ref_pos")
                rt, rsh = s_[f"rec_{ph}_true"].mean(), s_[f"rec_{ph}_shuf"].mean()
                rows.append(dict(model=r["model"].split("/")[-1], seed=r["seed"], state=fs, target=tg, phrasing=ph, layer=li, code=cn, rec=rec, rec_hook=rt, ref_sum=rsum, ref_sem=rsem, rec_shuf=rsh,
                                 kappa_sum=(rec - rsum) / (rsem - rsum), kappa_shuf=(rec - rsh) / (rsem - rsh),
                                 role=s_[f"role_{ph}_true"].mean(), role_shuf=s_[f"role_{ph}_shuf"].mean()))
    o = json.load(open(f"{R}/e43/{os.path.basename(f)}", encoding="utf-8"))
    po = pd.DataFrame(o["probe_rows"])
    li, cn = o["sel_whole"]
    a = po[(po.layer == li) & (po.code == cn) & (po.system == "whole")].rec_conv.mean(); b = pr[(pr.layer == li) & (pr.code == cn) & (pr.system == "whole")].rec_conv.mean()
    repro.append(abs(a - b))
e = pd.DataFrame(rows)
if len(e):
    e.to_csv(f"{R}/e53/e43_floors_rows.csv", index=False)
    P(f"reproduction of the logged whole-probe converse R2 at the selected layer: max |diff| = {max(repro):.4f} over {len(repro)} runs")
    for fs in ("whole", "period"):
        T = e[(e.state == fs) & (e.phrasing == "conv")].groupby("model")[["rec", "ref_sum", "ref_sem", "rec_shuf", "kappa_sum", "kappa_shuf", "role", "role_shuf"]].mean().round(3)
        T["n_seeds"] = e[(e.state == fs)].groupby("model").seed.nunique()
        P(f"state {fs}, converse sentences:"); P(T.to_string())
        T.to_csv(f"{R}/e53/e43_floors_{fs}.csv")
# ---------------------------------------------------------------- E45
P("\n=== E45: OBJr linear probe, (layer, code) by validation R2 per condition and seed")
rows = []
for f in sorted(glob.glob(f"{R}/e53/e45_shuf/*_s[0-9].json")):
    rows += json.load(open(f, encoding="utf-8"))
h = pd.DataFrame(rows)
if len(h):
    sel = h.loc[h.groupby(["model", "seed", "cond"]).rec_val.idxmax()]
    sel.to_csv(f"{R}/e53/e45_floors_per_seed.csv", index=False)
    orig = []
    for f in glob.glob(f"{R}/e45/*_s[0-9].json"):
        for r in json.load(open(f, encoding="utf-8"))["rows"]:
            if r.get("readout") == "OBJr" and r.get("probe") == "linear":
                orig.append(dict(model=r["model"], seed=r["seed"], cond=r["cond"], kappa_orig=r["kappa"], layer_orig=r["layer"]))
    m = sel.merge(pd.DataFrame(orig), on=["model", "seed", "cond"])
    P(f"reproduction vs results/e45: {len(m)} cells; max |kappa - kappa_orig| = {(m.kappa - m.kappa_orig).abs().max():.4f}; same layer {(m.layer == m.layer_orig).mean():.2f}")
    T = sel.groupby(["model", "cond"])[["kappa", "kappa_shuf", "ref_sum", "r2", "r2_shuf", "role_acc", "role_acc_shuf"]].mean().round(3)
    T["n"] = sel.groupby(["model", "cond"]).seed.nunique()
    T.to_csv(f"{R}/e53/e45_floors.csv")
    P(T.to_string())
open(f"{R}/e53/floors_summary.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
