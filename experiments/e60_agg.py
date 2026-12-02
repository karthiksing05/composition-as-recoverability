"""Aggregate E60 -> results/e60/summary.txt, summary.json.  usage: python e60_agg.py [results/e60]
Pooling as e56_agg.py (relations weighted by n, mean over seeds; kappa = (probe - ref_sum) / (ref_sem - ref_sum), mean of fig and gnd,
whole probe at the headline layer).  Role transfer = canonical-fitted figure probe, converse fresh nouns, chance 0.5, at the layer/code
chosen by canonical validation R2 (whole: layers < L; period, q, qdec: any layer); mean over the 5 relations.  Each cell: mean [min, max] over seeds."""
import glob, json, os, sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results/e60"
runs = {}
for f in sorted(glob.glob(os.path.join(d, "*_s?.json"))):
    r = json.load(open(f, encoding="utf-8"))
    runs.setdefault(r["model"], []).append(r)
short = lambda m: m.split("/")[-1]
lines = []
P = lambda s="": lines.append(s)


def kappa(r, ph):
    layer, code = r["headline_layer"], r["headline_code"]
    rows = [x for x in r["probe_rows"] if x["layer"] == layer and x["code"] == code]
    out = []
    for tg in ("fig", "gnd"):
        g = lambda s: np.mean([x[f"rec_{ph}"] for x in rows if x["system"] == s and x["target"] == tg])
        out.append((g("whole") - g("ref_sum")) / (g("ref_sem") - g("ref_sum")))
    return float(np.mean(out))


def pooled(r, ph, key):
    rows = [x for x in r["task"] if x["phrasing"] == ph]
    return float(np.average([x[key] for x in rows], weights=[x["n"] for x in rows]))


def ca(r, ps, key):
    return float(np.mean([x[key] for x in r["ca"]["rows"] if x["pset"] == ps and x["layer"] == r["headline_layer"]]))


def xfer(r, st, key):
    if st not in r["transfer_sel"]:
        return None
    li, code = r["transfer_sel"][st]
    return float(np.mean([x[key] for x in r["transfer_rows"] if x["state"] == st and x["layer"] == li and x["code"] == code]))


def cell(vals, nd=3):
    v = [x for x in vals if x is not None]
    if not v:
        return "n/a"
    return f"{np.mean(v):.{nd}f} [{np.min(v):.{nd}f}, {np.max(v):.{nd}f}]"


S = {}
P("E60 (Phase A2, PLAN_R13): new language-model architectures through the E43/E56 pipeline; mean [min, max] over noun seeds")
P("Registered thresholds (B1): POSITION if transfer < 0.30; MEANING if transfer >= 0.70.  B2: BLEND if kappa < 0.30.  B3: PROCEDURE if question-state transfer >= 0.70 while whole-state < 0.30.")
for model, rs in runs.items():
    m = short(model)
    n = len(rs)
    S[m] = {}
    P()
    P(f"== {m}  (family {rs[0].get('family')}, L = {rs[0]['nlayers']}, seeds {[r['seed'] for r in rs]}) ==")
    rowsout = [
        ("B6 canonical figure-question acc", [pooled(r, "canonical", "fig_acc") for r in rs]),
        ("B6 canonical ground-question acc", [pooled(r, "canonical", "gnd_acc") for r in rs]),
        ("B6 converse figure-question acc", [pooled(r, "converse", "fig_acc") for r in rs]),
        ("B6 converse ground-question acc", [pooled(r, "converse", "gnd_acc") for r in rs]),
        ("B6 converse acc (mean of the two)", [(pooled(r, "converse", "fig_acc") + pooled(r, "converse", "gnd_acc")) / 2 for r in rs]),
        ("B6 converse both questions right", [pooled(r, "converse", "both") for r in rs]),
        ("B1 role transfer, whole state (4 tokens), canonical-fit", [xfer(r, "whole", "role_conv") for r in rs]),
        ("B1 role transfer (a) period state, canonical-fit", [xfer(r, "period", "role_conv") for r in rs]),
        ("B1 role transfer (b) question state, canonical-fit", [xfer(r, "q", "role_conv") for r in rs]),
        ("B3 role transfer, decoder step-0 state (t5 only)", [xfer(r, "qdec", "role_conv") for r in rs]),
        ("   canonical-sentence role acc, whole / period / question", None),
        ("B2 ridge kappa, whole state, converse (E43 protocol)", [kappa(r, "conv") for r in rs]),
        ("B2 ridge kappa, whole state, canonical", [kappa(r, "can") for r in rs]),
        ("B2 CA(P1) at headline layer", [ca(r, "P1", "CA") for r in rs]),
        ("B2 CA(P2) at headline layer", [ca(r, "P2", "CA") for r in rs]),
        ("B2 CA(P1) canonical-only / converse-only", None),
        ("B2 RS(P1)", [ca(r, "P1", "RS") for r in rs]),
    ]
    for lab, v in rowsout:
        if v is None:
            if lab.startswith("   canonical"):
                P(f"  {lab:58s} " + " / ".join(cell([xfer(r, st, 'role_can') for r in rs], 2) for st in ("whole", "period", "q")))
            else:
                P(f"  {lab:58s} {cell([ca(r, 'P1', 'CA_can') for r in rs])}  /  {cell([ca(r, 'P1', 'CA_conv') for r in rs])}")
            continue
        P(f"  {lab:58s} {cell(v)}")
        S[m][lab] = v
    P(f"  layers: headline (whole, E43 rule) per seed {[r['headline_layer'] for r in rs]} code {[r['headline_code'] for r in rs]}")
    for st in ("whole", "period", "q", "qdec"):
        if st in rs[0]["transfer_sel"]:
            P(f"  layers: transfer selection '{st}' per seed {[tuple(r['transfer_sel'][st]) for r in rs]}")
    # B3 diagnostic per seed
    P("  per-seed converse transfer whole / period / question: " + "; ".join(
        f"s{r['seed']}: {xfer(r, 'whole', 'role_conv'):.3f} / {xfer(r, 'period', 'role_conv'):.3f} / {xfer(r, 'q', 'role_conv'):.3f}" for r in rs))
    P("  calibration CA (concat_meaning / sum / copy_position): " + " / ".join(f"{np.mean([r['ca']['calibration'][k]['CA'] for r in rs]):.3f}" for k in ("concat_meaning", "sum", "copy_position")))
open(os.path.join(d, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
json.dump(S, open(os.path.join(d, "summary.json"), "w", encoding="utf-8"), indent=1)
print("\n".join(lines))
