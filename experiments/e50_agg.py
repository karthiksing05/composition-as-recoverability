"""Aggregate E50 -> results/e50/summary.json, summary.txt.  usage: e50_agg.py [dir]"""
import glob, json, sys
import numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else "/coc/flash10/ksingara3/compositionality-theory/experiments/results/e50"
R = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(f"{d}/*_s[0-9].json"))]
models = sorted({r["model"] for r in R})
VLM = {"qwen25vl-7b", "llava-ov-7b"}
ms = lambda v: f"{np.mean(v):.3f}({np.std(v, ddof=1):.3f})" if len(v) > 1 else f"{np.mean(v):.3f}"
tab, out = {}, ["E50 attribute binding at random positions; mean(sd) over seeds", ""]
hdr = f"{'encoder':20s} {'n':>2s} {'kappa':>13s} {'k_max':>6s} {'floor_mean':>13s} {'floor_max':>9s} {'role_acc':>13s} {'pos_ctl':>13s} {'pos_max':>7s} {'VLM_acc':>13s} {'name_acc':>8s} {'VLM_namable':>11s}  layers/codes"
out.append(hdr)
for mdl in models:
    rs = [r for r in R if r["model"] == mdl]
    t = dict(n_seeds=len(rs), seeds=[r["seed"] for r in rs], kappa=[r["kappa"] for r in rs], floor_mean=[r["floor_kappa_mean"] for r in rs],
             floor_max=[r["floor_kappa_max"] for r in rs], role_acc=[r["role_acc"] for r in rs], floor_role_acc=[r["floor_role_acc"] for r in rs],
             pos_acc=[r["pos_acc"] for r in rs], matcher=[r["matcher"] for r in rs], layer_code=[f"{r['layer']}/{r['code']}" for r in rs])
    if mdl in VLM and all("behavior" in r for r in rs):
        t["vlm_acc"] = [r["behavior"]["acc"] for r in rs]; t["vlm_acc_red"] = [r["behavior"]["acc_red"] for r in rs]
        t["vlm_acc_blue"] = [r["behavior"]["acc_blue"] for r in rs]; t["vlm_frac_pred_A"] = [r["behavior"]["frac_pred_A"] for r in rs]
        t["vlm_acc_both_namable"] = [r["behavior"]["acc_both_namable"] for r in rs]; t["naming_acc"] = [r["naming"]["acc"] for r in rs]
        t["namable_shapes"] = [r["naming"]["namable"] for r in rs]
    tab[mdl] = t
    v = lambda k: ms(t[k]) if k in t and None not in t[k] else "-"
    out.append(f"{mdl:20s} {len(rs):2d} {v('kappa'):>13s} {max(t['kappa']):6.3f} {v('floor_mean'):>13s} {max(t['floor_max']):9.3f} {v('role_acc'):>13s} "
               f"{v('pos_acc'):>13s} {max(t['pos_acc']):7.3f} {v('vlm_acc'):>13s} {v('naming_acc'):>8s} {v('vlm_acc_both_namable'):>11s}  {','.join(t['layer_code'])}")
out.append("")
for mdl in sorted(VLM & set(models)):
    t = tab[mdl]
    if "vlm_acc" in t:
        out.append(f"{mdl}: forced-choice acc {ms(t['vlm_acc'])} (red {ms(t['vlm_acc_red'])}, blue {ms(t['vlm_acc_blue'])}); fraction answering A {ms(t['vlm_frac_pred_A'])}; "
                   f"naming alone (24-way) {ms(t['naming_acc'])}; namable shapes per seed: {[len(x) for x in t['namable_shapes']]}")
        pers = {}
        for r in R:
            if r["model"] == mdl:
                for k, a in r["naming"]["per_shape"].items():
                    pers.setdefault(k, []).append(a)
        out.append("  naming per shape (mean over seeds): " + ", ".join(f"{k} {np.mean(v):.2f}" for k, v in pers.items()))
# registered prediction
trained = [m for m in models if not m.startswith("rand-")]
kmean = {m: float(np.mean(tab[m]["kappa"])) for m in models}
vl = {m: float(np.mean(tab[m]["vlm_acc"])) for m in VLM & set(models) if "vlm_acc" in tab[m]}
pred = dict(
    kappa_mean_by_encoder=kmean,
    trained_encoders_linear_kappa_below_0p3=[m for m in trained if kmean[m] < 0.3],
    trained_encoders_linear_kappa_at_least_0p3=[m for m in trained if kmean[m] >= 0.3],
    trained_encoders_linear_kappa_at_least_0p7=[m for m in trained if kmean[m] >= 0.7],
    vlm_acc_mean=vl, vlm_acc_at_least_0p9={m: v >= 0.9 for m, v in vl.items()},
    vlm_acc_near_0p5_within_0p1={m: abs(v - 0.5) <= 0.1 for m, v in vl.items()},
    position_control_max_over_runs=max(max(tab[m]["pos_acc"]) for m in models), position_control_all_below_0p55=bool(all(max(tab[m]["pos_acc"]) < 0.55 for m in models)),
    behavior_beyond_probe_holds=bool(len(trained) > 0 and all(kmean[m] < 0.3 for m in trained) and vl and all(v >= 0.9 for v in vl.values())),
    weak_form_reading_holds=bool(len(trained) > 0 and all(kmean[m] >= 0.7 for m in trained) and vl and all(abs(v - 0.5) <= 0.1 for v in vl.values())),
)
out.append("\nregistered prediction (kappa = mean over seeds): " + json.dumps(pred))
with open(f"{d}/summary.json", "w", encoding="utf-8") as f:
    json.dump(dict(per_seed=R, table=tab, prediction_check=pred), f, indent=1)
with open(f"{d}/summary.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print("\n".join(out))
