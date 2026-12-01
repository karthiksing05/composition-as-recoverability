"""Aggregate E45 -> results/e45/summary.json, summary.txt.  usage: e45_agg.py [dir]"""
import glob, json, sys
import numpy as np, pandas as pd
d = sys.argv[1] if len(sys.argv) > 1 else "/coc/flash10/ksingara3/compositionality-theory/experiments/results/e45"
rows, caps, metas = [], [], []
for f in sorted(glob.glob(f"{d}/*_s[0-9].json")):
    j = json.load(open(f, encoding="utf-8"))
    rows += j["rows"]
    metas.append(dict(model=j["rows"][0]["model"], seed=j["rows"][0]["seed"], **j["meta"]))
    if j["caption"]:
        caps.append(dict(model=j["rows"][0]["model"], seed=j["rows"][0]["seed"], **j["caption"]))
df = pd.DataFrame(rows)
ms = lambda s: f"{s.mean():.3f}({s.std():.3f})" if len(s) > 1 else f"{s.mean():.3f}"
out = ["E45 occlusion; mean(sd) over seeds"]
summ = {"per_seed": rows, "meta": metas, "caption_per_seed": caps}
models = sorted(df.model.unique())
tab = {}
for mdl in models:
    t = {}
    for cond in ("occ", "sep"):
        for ro, pr in (("OBJr", "linear"), ("OBJr", "mlp"), ("ctl_absx", "linear"), ("ctl_absx", "mlp")):
            s = df[(df.model == mdl) & (df.cond == cond) & (df.readout == ro) & (df.probe == pr)]
            if len(s):
                t[f"{cond}_{ro}_{pr}"] = dict(kappa=float(s.kappa.mean()), kappa_sd=float(s.kappa.std()) if len(s) > 1 else None, kappa_max=float(s.kappa.max()),
                                              role_acc=float(s.role_acc.mean()), matcher=float(s.matcher.mean()) if s.matcher.notna().any() else None, n=int(len(s)))
        s = df[(df.model == mdl) & (df.cond == cond) & (df.readout == "pos_only_mlp")]
        if len(s):
            t[f"{cond}_pos_only_mlp"] = dict(acc=float(s.role_acc.mean()), acc_sd=float(s.role_acc.std()) if len(s) > 1 else None, acc_max=float(s.role_acc.max()))
    c = [x for x in caps if x["model"] == mdl]
    if c:
        t["caption_in_front"] = float(np.mean([x["caption_in_front"] for x in c])); t["caption_balanced"] = float(np.mean([x["caption_balanced"] for x in c]))
    tab[mdl] = t
    out.append(f"\n== {mdl}")
    for k in ("occ", "sep"):
        for ro in ("OBJr", "ctl_absx"):
            for pr in ("linear", "mlp"):
                v = t.get(f"{k}_{ro}_{pr}")
                if v:
                    out.append(f"  {k:3s} {ro:9s} {pr:6s} kappa {v['kappa']:.3f} (sd {v['kappa_sd'] if v['kappa_sd'] is not None else float('nan'):.3f}, max {v['kappa_max']:.3f})  role_acc {v['role_acc']:.3f}  matcher {v['matcher'] if v['matcher'] is None else round(v['matcher'], 3)}")
        v = t.get(f"{k}_pos_only_mlp")
        if v:
            out.append(f"  {k:3s} position-only MLP slot-1-is-figure accuracy {v['acc']:.3f} (max over seeds {v['acc_max']:.3f})")
    if c:
        out.append(f"  caption 'x in front of y' vs swapped: {t['caption_in_front']:.3f}; order-balanced (front/behind): {t['caption_balanced']:.3f}")
mm = pd.DataFrame(metas)
out.append("\nlayout: overlap range [0.20,0.40] of box area; occ mean overlap %.3f; fraction figure-left occ %.3f, figure-above %.3f" % (
    mm.occ_mean_overlap.mean(), mm.occ_frac_fig_left.mean(), mm.occ_frac_fig_above.mean()))
# registered prediction
lin = {m_: tab[m_].get("occ_OBJr_linear", {}).get("kappa") for m_ in models}
mlp = {m_: tab[m_].get("occ_OBJr_mlp", {}).get("kappa") for m_ in models}
low = all(v is not None and v < 0.3 for v in lin.values())
high = [m_ for m_, v in lin.items() if v is not None and v >= 0.7]
posok = all(tab[m_].get("occ_pos_only_mlp", {}).get("acc", 1) < 0.55 for m_ in models)
cap_near = {m_: tab[m_]["caption_in_front"] for m_ in models if "caption_in_front" in tab[m_]}
pred = dict(linear_kappa_below_0p3_in_every_encoder=bool(low), encoders_with_linear_kappa_ge_0p7=high,
            mlp_exceeds_linear=[m_ for m_ in models if mlp[m_] is not None and lin[m_] is not None and mlp[m_] > lin[m_]],
            position_control_at_chance_lt_0p55=bool(posok), caption_in_front=cap_near)
out.append("\nregistered prediction: " + json.dumps(pred))
summ["table"] = tab; summ["prediction_check"] = pred
with open(f"{d}/summary.json", "w", encoding="utf-8") as f:
    json.dump(summ, f, indent=1)
with open(f"{d}/summary.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print("\n".join(out))
