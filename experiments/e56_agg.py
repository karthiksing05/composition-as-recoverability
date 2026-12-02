"""Aggregate E56 (notes/audit/PLAN_R12.md).  usage: python e56_agg.py [results/e56]   -> summary.txt, summary.json
Registered scoring rules (fixed before any full run):
  task success   = converse answer accuracy, mean of the figure- and ground-question accuracies (three-way argmax among A, B, C,
                   fresh nouns, pooled over relations weighted by n, mean over seeds).  role transfer = both questions right on the
                   same converse sentence.
  CA headline    = all-sentence-token state (P1) at the E43 validation-selected layer (whole-probe validation R2, layers < L);
                   P2 (noun spans + period) reported beside it.  Mean over 5 relations and 3 seeds.
  kappa          = kappa_sem of the whole probe (E43 protocol) on converse sentences at the same layer/code, mean of figure and
                   ground targets.
  Spearman over models (mean over seeds).  Meaning-answerers = converse accuracy >= 0.7, word-order answerers < 0.7; prediction 2
  compares mean CA_conv (CA within converse sentences) between the groups.
"""
import glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr

d = sys.argv[1] if len(sys.argv) > 1 else "results/e56"
runs = {}
for f in sorted(glob.glob(os.path.join(d, "*_s?.json"))):
    r = json.load(open(f, encoding="utf-8"))
    runs.setdefault(r["model"], []).append(r)
short = lambda m: m.split("/")[-1]
lines = []
P = lambda s="": lines.append(s)
M = {}


def kappa(r, fs, ph):
    layer, code = r["headline_layer"], r["headline_code"]
    rows = [x for x in r["probe_rows"] if x["layer"] == layer and x["code"] == code]
    out = []
    for tg in ("fig", "gnd"):
        g = lambda s: np.mean([x[f"rec_{ph}"] for x in rows if x["system"] == s and x["target"] == tg])
        m, rs, rsem = g(fs), g("ref_sum"), g("ref_sem")
        out.append((m - rs) / (rsem - rs))
    return float(np.mean(out))


def pooled(r, ph, key):
    rows = [x for x in r["task"] if x["phrasing"] == ph]
    return float(np.average([x[key] for x in rows], weights=[x["n"] for x in rows]))


for model, rs in runs.items():
    m = short(model)
    o = dict(seeds=[r["seed"] for r in rs], layers=[r["headline_layer"] for r in rs], L=rs[0]["nlayers"])
    for ph, nm in (("canonical", "can"), ("converse", "conv")):
        for k in ("fig_acc", "gnd_acc", "both"):
            o[f"{nm}_{k}"] = float(np.mean([pooled(r, ph, k) for r in rs]))
    o["conv_acc"] = (o["conv_fig_acc"] + o["conv_gnd_acc"]) / 2
    o["can_acc"] = (o["can_fig_acc"] + o["can_gnd_acc"]) / 2
    o["kappa_conv"] = float(np.mean([kappa(r, "whole", "conv") for r in rs]))
    o["kappa_can"] = float(np.mean([kappa(r, "whole", "can") for r in rs]))
    o["kappa_period_conv"] = float(np.mean([kappa(r, "period", "conv") for r in rs])) if False else None
    for ps in ("P1", "P2"):
        for key in ("CA", "CI1", "CI2", "RS", "CA_can", "CA_conv", "CImap"):
            o[f"{ps}_{key}"] = float(np.mean([np.mean([x[key] for x in r["ca"]["rows"] if x["pset"] == ps and x["layer"] == r["headline_layer"]]) for r in rs]))
    # curves (layer -> mean over relations and seeds); seeds share the grid except the selected layer, so average per layer present
    o["curve"] = {}
    for ps in ("P1", "P2"):
        lay = sorted({x["layer"] for r in rs for x in r["ca"]["rows"]})
        o["curve"][ps] = {str(li): float(np.mean([x["CA"] for r in rs for x in r["ca"]["rows"] if x["pset"] == ps and x["layer"] == li])) for li in lay}
    # fixed relative depth robustness: layer nearest L/2 (multiple of 4)
    mid = min(range(0, o["L"] + 1, 4), key=lambda li: abs(li - o["L"] / 2))
    o["mid_layer"] = mid
    o["P1_CA_mid"] = o["curve"]["P1"][str(mid)]
    o["calib"] = {k: float(np.mean([r["ca"]["calibration"][k]["CA"] for r in rs])) for k in ("concat_meaning", "sum", "copy_position")}
    o["calib_copy_CI"] = float(np.mean([(r["ca"]["calibration"]["copy_position"]["CI1"] + r["ca"]["calibration"]["copy_position"]["CI2"]) / 2 for r in rs]))
    o["n_swaps"] = [r["ca"]["n_swaps_test"] for r in rs]
    # E43 cross-check of the unedited accuracies where E43 exists
    f43 = os.path.join(os.path.dirname(os.path.abspath(d)), "e43", f"{model.replace('/', '_')}_s0.json")
    if os.path.exists(f43):
        e = [json.load(open(f43.replace("_s0", f"_s{s}"), encoding="utf-8")) for s in o["seeds"] if os.path.exists(f43.replace("_s0", f"_s{s}"))]
        ac = {}
        for ph in ("converse",):
            rows = [x for r in e for x in r["edit_rows"] if x["edit"] == "none" and x["phrasing"] == ph]
            if rows:
                ac[ph] = (float(np.average([x["fig_A"] for x in rows], weights=[x["n"] for x in rows])), float(np.average([x["gnd_B"] for x in rows], weights=[x["n"] for x in rows])))
        o["e43_conv_fig_gnd"] = ac.get("converse")
    M[m] = o

names = list(M)
P("E56: context-agnostic composition (CA) vs compositional task success, 7B-class language models")
P("Layer rule (registered): E43 validation rule (whole-probe validation R2, layers < L); function-chosen rule unavailable (no validation-part one-role edit run exists for these models).")
P()
P("Table 1: task success on new nouns (three-way argmax among A, B, C; mean over seeds), ridge kappa, CA at the headline layer")
P(f"{'model':22s} {'L':>3s} {'lyr':>7s} {'can f/g':>11s} {'conv f/g':>11s} {'conv acc':>8s} {'transfer':>8s} {'kappa_c':>7s} {'CA(P1)':>7s} {'CA(P2)':>7s} {'CI1':>5s} {'CI2':>5s} {'RS':>5s} {'CAcan':>6s} {'CAcnv':>6s} {'CImap':>6s} {'CA mid':>6s}")
for m in names:
    o = M[m]
    P(f"{m:22s} {o['L']:3d} {','.join(map(str, o['layers'])):>7s} {o['can_fig_acc']:.2f}/{o['can_gnd_acc']:.2f}  {o['conv_fig_acc']:.2f}/{o['conv_gnd_acc']:.2f}  {o['conv_acc']:8.3f} {o['conv_both']:8.3f} {o['kappa_conv']:7.3f} "
      f"{o['P1_CA']:7.3f} {o['P2_CA']:7.3f} {o['P1_CI1']:5.2f} {o['P1_CI2']:5.2f} {o['P1_RS']:5.2f} {o['P1_CA_can']:6.3f} {o['P1_CA_conv']:6.3f} {o['P1_CImap']:6.3f} {o['P1_CA_mid']:6.3f}")
P("  (can f/g, conv f/g = figure-question / ground-question accuracy; transfer = both questions right on the same converse sentence; "
  "CA columns after CA(P2) are P1; mid = CA(P1) at the multiple of 4 nearest L/2)")
P()
P("Table 2: constructed calibration with each model's own part vectors (CA; copy-by-position CI beside)")
for m in names:
    o = M[m]
    P(f"  {m:22s} concat_meaning {o['calib']['concat_meaning']:.3f}  sum {o['calib']['sum']:.3f}  copy_position {o['calib']['copy_position']:.3f} (CI {o['calib_copy_CI']:.3f})")
P()
P("Table 3: CA curves over layers (P1 all sentence tokens | P2 noun spans + period); mean over relations and seeds")
for m in names:
    o = M[m]
    P(f"  {m}")
    P("    P1 " + " ".join(f"{l}:{v:.2f}" for l, v in o["curve"]["P1"].items()))
    P("    P2 " + " ".join(f"{l}:{v:.2f}" for l, v in o["curve"]["P2"].items()))
P()
P("E43 cross-check (converse fig/gnd accuracy, E43 'none' row vs this run), where E43 exists:")
for m in names:
    o = M[m]
    if o.get("e43_conv_fig_gnd"):
        P(f"  {m:22s} E43 {o['e43_conv_fig_gnd'][0]:.3f}/{o['e43_conv_fig_gnd'][1]:.3f}   E56 {o['conv_fig_acc']:.3f}/{o['conv_gnd_acc']:.3f}")
P()
y = np.array([M[m]["conv_acc"] for m in names]); n = len(names)
rho = {}
def sp(x, yy):
    return float(spearmanr(x, yy).statistic) if len(set(x)) > 1 else float("nan")
for lab, key in (("CA(P1) [headline]", "P1_CA"), ("CA(P2)", "P2_CA"), ("CA(P1) at L/2", "P1_CA_mid"), ("CImap(P1)", "P1_CImap"), ("kappa (ridge, converse)", "kappa_conv")):
    rho[lab] = sp([M[m][key] for m in names], y)
yb = np.array([M[m]["conv_both"] for m in names])
rho_t = {"CA(P1) vs role transfer": sp([M[m]["P1_CA"] for m in names], yb), "kappa vs role transfer": sp([M[m]["kappa_conv"] for m in names], yb)}
P(f"Spearman rho over n = {n} models with converse answer accuracy:")
for k, v in rho.items():
    P(f"  rho({k}, converse accuracy) = {v:.3f}")
for k, v in rho_t.items():
    P(f"  rho {k} = {v:.3f}")
P()
P("Registered predictions (PLAN_R12 E56), verdicts:")
ca_rho = rho["CA(P1) [headline]"]; k_rho = rho["kappa (ridge, converse)"]
P("  Prediction 1: 'Spearman rho(CA, converse answer accuracy) >= 0.7 over >= 7 models'  -> "
  + (f"rho = {ca_rho:.3f}, n = {n}: " + ("MET" if (ca_rho >= 0.7 and n >= 7) else "NOT MET") + (" (n < 7)" if n < 7 else "")))
P("  Against: 'rho < 0.3'  -> " + ("AGAINST CONDITION HOLDS (rho < 0.3)" if ca_rho < 0.3 else "against condition does not hold"))
mean_g = [m for m in names if M[m]["conv_acc"] >= 0.7]; word_g = [m for m in names if M[m]["conv_acc"] < 0.7]
if mean_g and word_g:
    a, b = np.mean([M[m]["P1_CA_conv"] for m in mean_g]), np.mean([M[m]["P1_CA_conv"] for m in word_g])
    a2, b2 = np.mean([M[m]["P1_CA_can"] for m in mean_g]), np.mean([M[m]["P1_CA_can"] for m in word_g])
    P(f"  Prediction 2: 'CA by phrasing is higher in models that answer by meaning than in models that answer by word order' -> mean CA_conv meaning-answerers {a:.3f} ({', '.join(mean_g)}) vs word-order {b:.3f} ({', '.join(word_g)}): "
      + ("MET" if a > b else "NOT MET") + f"; CA_can {a2:.3f} vs {b2:.3f}")
else:
    P(f"  Prediction 2: groups degenerate (meaning-answerers {mean_g}, word-order {word_g}); not testable by the registered split")
P(f"  Ridge kappa beside CA: rho(kappa, converse accuracy) = {k_rho:.3f}; |rho_CA| - |rho_kappa| = {abs(ca_rho) - abs(k_rho):.3f}")
P()
P("Per-model seeds and pool sizes (test swaps per seed): " + "; ".join(f"{m}: seeds {M[m]['seeds']} swaps {M[m]['n_swaps']}" for m in names))
open(os.path.join(d, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump(dict(models=M, rho=rho, rho_transfer=rho_t), open(os.path.join(d, "summary.json"), "w", encoding="utf-8"), indent=1)
print("\n".join(lines))
