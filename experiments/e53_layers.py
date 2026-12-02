"""E53(c): kappa against layer for E34, E43 and E45, from logged per-layer rows (E34, E43: results/e34, results/e43) and from the
E45 rerun rows (results/e53/e45_shuf; E45 logs only the selected layer).  One registered layer rule per family, the E43 rule:
(layer, code) with the highest validation R2, chosen per seed.  Figures: notes/audit/figs/e53_layers_{e34,e43,e45}.png;
numbers: results/e53/layers_summary.txt (+ layers_*.csv)."""
import glob, json, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "results"; FIG = "../notes/audit/figs"
L = []; P = L.append
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

def lnum(s):
    m = re.match(r"L(\d+)$", str(s))
    return int(m.group(1)) if m else None

# ------------------------------------------------------------ E34
rows = []
for f in sorted(glob.glob(f"{R}/e34/*_s[0-9].json")):
    rows += [r for r in json.load(open(f, encoding="utf-8")) if r["cond"] != "meta"]
d = pd.DataFrame(rows)
d["rec_val"] = d[["rec_val_role1", "rec_val_role2"]].mean(1)
d["role_acc"] = d[["role_fresh_role1", "role_fresh_role2"]].mean(1)
def blk(s):  # encoder "L12" -> 12 ; diffusion "300_up1" -> block order
    if lnum(s) is not None:
        return lnum(s)
    return {"mid": 0, "up0": 1, "up1": 2, "up2": 3, "up3": 4}.get(str(s).split("_")[-1], None)
d["pos"] = d.layer.map(blk)
d["blk"] = d.layer.map(lambda s: str(s).split("_")[-1] if lnum(s) is None else None)
P("=== E34 kappa (G2 readout, cond fixed and rand) against layer: per (system, layer position) the (code[, timestep]) with the best validation R2 per seed, kappa on fresh, mean over seeds")
fig, axs = plt.subplots(1, 3, figsize=(10, 3.0))
out34 = []
for ax, (cond, rd) in zip(axs, (("fixed", "G2"), ("rand", "G2"), ("rand", "OBJr"))):
    g = d[(d.cond == cond) & (d.readout == rd)]
    for sysn, gs in g.groupby("model"):
        best = gs.loc[gs.groupby(["seed", "pos"]).rec_val.idxmax()]
        c = best.groupby("pos").kappa_mean.mean().sort_index()
        if len(c) < 2:
            continue
        x = np.arange(len(c)) if gs.blk.notna().any() else c.index.values / c.index.max()
        ax.plot(x, c.values, marker="o", ms=3, lw=1, label=sysn)
        sel = gs.loc[gs.groupby("seed").rec_val.idxmax()]
        ax.plot([], [])
        sk = sel.kappa_mean.mean(); sp_ = sel.pos.mean()
        out34.append(dict(system=sysn, cond=cond, readout=rd, selected_kappa=sk, best_layer_kappa=float(c.max()), worst_layer_kappa=float(c.min()), n_layers=len(c)))
    ax.axhline(0, color="k", lw=0.5); ax.set_title(f"E34 {rd}, {cond}"); ax.set_xlabel("relative depth (diffusion: block index)"); ax.set_ylabel("kappa")
axs[2].legend(fontsize=5, ncol=2)
fig.tight_layout(); fig.savefig(f"{FIG}/e53_layers_e34.png", dpi=150); plt.close(fig)
o = pd.DataFrame(out34); o.to_csv(f"{R}/e53/layers_e34.csv", index=False)
P(o.round(3).to_string(index=False))

# ------------------------------------------------------------ E43
P("\n=== E43 whole probe kappa_sem (converse, figure target) against layer; code per layer by validation R2; mean over relations and seeds")
fig, ax = plt.subplots(1, 2, figsize=(7, 3.0))
out43 = []
byl = {}
for f in sorted(glob.glob(f"{R}/e43/*_s[0-9].json")):
    r = json.load(open(f, encoding="utf-8"))
    pr = pd.DataFrame(r["probe_rows"]); pr = pr[(pr.system == "whole") & (pr.target == "fig")]
    ref = pd.DataFrame(r["probe_rows"]); 
    m = r["model"].split("/")[-1]
    for (li, cn), g in pr.groupby(["layer", "code"]):
        rs = ref[(ref.layer == li) & (ref.code == cn) & (ref.system == "ref_sum") & (ref.target == "fig")].rec_conv.mean()
        rsem = ref[(ref.layer == li) & (ref.code == cn) & (ref.system == "ref_sem") & (ref.target == "fig")].rec_conv.mean()
        byl.setdefault((m, r["seed"], li), []).append(dict(code=cn, val=g.val_rec.mean(), k=(g.rec_conv.mean() - rs) / (rsem - rs), role=g.role_conv.mean(), nl=r["nlayers"], sel=list(r["sel_whole"])))
curves = {}
for (m, s, li), lst in byl.items():
    b = max(lst, key=lambda x: x["val"])
    curves.setdefault(m, {}).setdefault(li, []).append((b["k"], b["role"], b["nl"], b["sel"][0] == li and b["sel"][1] == b["code"]))
for m, c in curves.items():
    ls = sorted(c)
    nl = c[ls[0]][0][2]
    k = [np.mean([x[0] for x in c[l]]) for l in ls]; ro = [np.mean([x[1] for x in c[l]]) for l in ls]
    ax[0].plot(np.array(ls) / nl, k, marker="o", ms=2.5, lw=1, label=m); ax[1].plot(np.array(ls) / nl, ro, marker="o", ms=2.5, lw=1, label=m)
    selk = [x[0] for l in ls for x in c[l] if x[3]]
    out43.append(dict(model=m, selected_layer_kappa=float(np.mean(selk)) if selk else np.nan, best_layer_kappa=max(k), best_layer=ls[int(np.argmax(k))], worst_kappa=min(k), n_layers=len(ls), role_at_best=ro[int(np.argmax(k))]))
ax[0].set_ylabel("kappa_sem (converse, figure)"); ax[1].set_ylabel("role accuracy (converse, figure)")
for a_ in ax:
    a_.set_xlabel("layer / depth"); a_.axhline(0, color="k", lw=0.5)
ax[1].axhline(0.5, color="k", lw=0.5, ls=":"); ax[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(f"{FIG}/e53_layers_e43.png", dpi=150); plt.close(fig)
o = pd.DataFrame(out43); o.to_csv(f"{R}/e53/layers_e43.csv", index=False)
P(o.round(3).to_string(index=False))

# ------------------------------------------------------------ E45
rows = []
for f in sorted(glob.glob(f"{R}/e53/e45_shuf/*_s[0-9].json")):
    rows += json.load(open(f, encoding="utf-8"))
if rows:
    h = pd.DataFrame(rows)
    h["pos"] = h.layer.map(lnum)
    P("\n=== E45 OBJr linear kappa against layer (rerun at all four extracted layers; code per layer by validation R2; mean over seeds), sum-reference and shuffled-role kappa")
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.0))
    out45 = []
    for ax, cond in zip(axs, ("occ", "sep")):
        for sysn, gs in h[h.cond == cond].groupby("model"):
            best = gs.loc[gs.groupby(["seed", "pos"]).rec_val.idxmax()]
            c = best.groupby("pos")[["kappa", "kappa_shuf"]].mean().sort_index()
            ln, = ax.plot(c.index / c.index.max(), c.kappa, marker="o", ms=3, lw=1, label=sysn)
            ax.plot(c.index / c.index.max(), c.kappa_shuf, marker="s", ms=2, lw=0.6, ls="--", color=ln.get_color())
            sel = gs.loc[gs.groupby("seed").rec_val.idxmax()]
            out45.append(dict(system=sysn, cond=cond, selected_kappa=sel.kappa.mean(), selected_kappa_shuf=sel.kappa_shuf.mean(), best_layer_kappa=float(c.kappa.max()), worst_layer_kappa=float(c.kappa.min())))
        ax.axhline(0, color="k", lw=0.5); ax.set_title(f"E45 {cond} (solid: sum reference, dashed: shuffled-role)"); ax.set_xlabel("relative depth"); ax.set_ylabel("kappa")
    axs[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(f"{FIG}/e53_layers_e45.png", dpi=150); plt.close(fig)
    o = pd.DataFrame(out45); o.to_csv(f"{R}/e53/layers_e45.csv", index=False)
    P(o.round(3).to_string(index=False))
else:
    P("\nE45 rerun rows not available; no E45 layer curve")
open(f"{R}/e53/layers_summary.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
