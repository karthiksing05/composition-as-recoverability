"""E64 (PLAN_R14): Gemma-2 text encoders of Lumina-Image 2.0 / SANA.  Reads results/e64/*_s?.json (E60 pipeline) and the existing E31/E57
GroundingDINO placement metrics (thr 0.35, 150 pairs x 3 relations x 2 seeds, both phrasings); writes results/e64/summary.txt + summary.json.
Placement (figure in place) per phrasing = rel_acc of the d1 rows, averaged over the 3 relations (E57 convention) and also pooled by n_both.
Encoder answer accuracy = mean of figure- and ground-question accuracy (E60 'B6 ... (mean of the two)'), pooled over relations by n, per seed.
Class (R13 rules + Amendments 1-2): BLEND if RS(P1) < 0.50; B1 MEANING if canonical-fitted role transfer of the state before the question
(whole or period state) >= 0.70; B1 POSITION if both < 0.30 (or CA across phrasings within 0.05 of the copy-by-position calibration while
CA within one phrasing >= 0.85); B3 PROCEDURE if converse answer acc >= 0.70 while B1 POSITION."""
import glob, json, os
import numpy as np

R = "/coc/flash10/ksingara3/compositionality-theory"
OUT = f"{R}/experiments/results/e64"
DEN = {"lumina": f"{R}/results/e31/d1_metrics_lumina_thr0.35.json", "sana": f"{R}/experiments/results/e57/d1_metrics_sana_thr0.35.json"}
PAIRS = {"google/gemma-2-2b": ("lumina", "Lumina-Image 2.0"), "sana/gemma-2-2b-it": ("sana", "SANA bundled gemma-2-2b-it (Amendment 1)")}
L = []
P = lambda s="": (L.append(s), print(s))


def pooled(r, ph, key):
    rows = [x for x in r["task"] if x["phrasing"] == ph]
    return float(np.average([x[key] for x in rows], weights=[x["n"] for x in rows]))


def acc(r, ph):
    return (pooled(r, ph, "fig_acc") + pooled(r, ph, "gnd_acc")) / 2


def xfer(r, st, key="role_conv"):
    if st not in r["transfer_sel"]:
        return None
    li, code = r["transfer_sel"][st]
    return float(np.mean([x[key] for x in r["transfer_rows"] if x["state"] == st and x["layer"] == li and x["code"] == code]))


def ca(r, ps, key):
    return float(np.mean([x[key] for x in r["ca"]["rows"] if x["pset"] == ps and x["layer"] == r["headline_layer"]]))


def den(key):
    rows = [x for x in json.load(open(DEN[key], encoding="utf-8"))["rows"] if x["kind"] == "pairs"]
    o = {}
    for ph in ("canon", "conv"):
        rr = [x for x in rows if x["phr"] == ph]
        o[ph] = dict(mean=float(np.mean([x["rel_acc"] for x in rr])), pooled=float(np.average([x["rel_acc"] for x in rr], weights=[x["n_both"] for x in rr])),
                     per_rel={x["rel"]: x["rel_acc"] for x in rr}, n_both={x["rel"]: x["n_both"] for x in rr})
    return o


S = {}
P("E64 (PLAN_R14): Gemma-2 caption encoders of text-to-image models; encoder battery per noun seed + denoiser placement; P64a/P64b scored")
for model, (dk, dname) in PAIRS.items():
    fs = sorted(glob.glob(f"{OUT}/{model.replace('/', '_')}_s?.json"))
    rs = [json.load(open(f, encoding="utf-8")) for f in fs]
    if not rs:
        P(f"\n{model}: no result files"); continue
    P(f"\n== encoder {model} -> denoiser {dname}; seeds {[r['seed'] for r in rs]}, L = {rs[0]['nlayers']} ==")
    P(f"  {'seed':>4s} {'can acc':>8s} {'conv acc':>8s} {'conv/can':>8s} {'fig can':>8s} {'fig conv':>8s} {'gnd conv':>8s} | transfer whole/period/q | CA(P1) can-only/conv-only/all  copy-pos RS")
    perseed = []
    for r in rs:
        c, v = acc(r, "canonical"), acc(r, "converse")
        calib = r["ca"]["calibration"]["copy_position"]["CA"]
        d = dict(seed=r["seed"], can=c, conv=v, ratio=v / c, fig_can=pooled(r, "canonical", "fig_acc"), fig_conv=pooled(r, "converse", "fig_acc"),
                 gnd_conv=pooled(r, "converse", "gnd_acc"), tw=xfer(r, "whole"), tp=xfer(r, "period"), tq=xfer(r, "q"),
                 ca_can=ca(r, "P1", "CA_can"), ca_conv=ca(r, "P1", "CA_conv"), ca_all=ca(r, "P1", "CA"), calib_copy=calib, rs=ca(r, "P1", "RS"))
        perseed.append(d)
        P(f"  {d['seed']:>4d} {c:8.3f} {v:8.3f} {d['ratio']:8.3f} {d['fig_can']:8.3f} {d['fig_conv']:8.3f} {d['gnd_conv']:8.3f} | {d['tw']:.3f} / {d['tp']:.3f} / {d['tq']:.3f} | {d['ca_can']:.3f} / {d['ca_conv']:.3f} / {d['ca_all']:.3f}  {calib:.3f}  {d['rs']:.3f}")
    m = lambda k: float(np.mean([d[k] for d in perseed]))
    conv, can = m("conv"), m("can")
    eratio = conv / can
    P(f"  mean over seeds: canonical acc {can:.3f}, converse acc {conv:.3f}, converse/canonical {eratio:.3f} (per-seed ratios {[round(d['ratio'], 3) for d in perseed]})")
    P(f"  mean transfer whole/period/question {m('tw'):.3f} / {m('tp'):.3f} / {m('tq'):.3f}; RS {m('rs'):.3f}; CA all {m('ca_all'):.3f} vs copy-by-position {m('calib_copy'):.3f}")
    dn = den(dk)
    dr_mean, dr_pool = dn["conv"]["mean"] / dn["canon"]["mean"], dn["conv"]["pooled"] / dn["canon"]["pooled"]
    P(f"  denoiser ({dname}) figure in place: canonical {dn['canon']['mean']:.3f}, converse {dn['conv']['mean']:.3f} (mean over relations; pooled by n_both {dn['canon']['pooled']:.3f} / {dn['conv']['pooled']:.3f})")
    P(f"    per relation canonical {', '.join(f'{k} {v:.3f}' for k, v in dn['canon']['per_rel'].items())}; converse {', '.join(f'{k} {v:.3f}' for k, v in dn['conv']['per_rel'].items())}")
    P(f"    converse/canonical placement ratio {dr_mean:.3f} (relation mean; pooled {dr_pool:.3f})")
    # class
    blend = m("rs") < 0.50
    meaning = max(m("tw"), m("tp")) >= 0.70
    pos = (max(m("tw"), m("tp")) < 0.30) or (abs(m("ca_all") - m("calib_copy")) <= 0.05 and min(m("ca_can"), m("ca_conv")) >= 0.85)
    proc = conv >= 0.70
    cls = "(a) pooling" if blend else "(d) explicit role structure" if meaning else "(c) read-time routing" if pos and proc else "(b) positional binding" if pos else "unclassified"
    P(f"  class: B2 BLEND={blend} (RS {m('rs'):.3f}); B1 MEANING={meaning}, POSITION={pos}; B3 PROCEDURE (converse acc >= 0.70)={proc}  ->  {cls}")
    p64a = conv >= 0.80
    p64b = (dr_mean < 0.90) and (eratio >= 0.95)
    P(f"  P64a (converse acc >= 0.80): {conv:.3f} -> {'HOLDS' if p64a else 'FAILS (pair reported, not scored)'}")
    if p64a:
        P(f"  P64b (placement ratio < 0.90 AND encoder ratio >= 0.95): placement {dr_mean:.3f} {'<' if dr_mean < 0.9 else '>='} 0.90; encoder {eratio:.3f} {'>=' if eratio >= 0.95 else '<'} 0.95 -> {'HOLDS' if p64b else 'FAILS'}")
    else:
        P(f"  P64b: not scored (descriptive: placement ratio {dr_mean:.3f}, encoder ratio {eratio:.3f})")
    S[model] = dict(denoiser=dname, per_seed=perseed, mean_conv=conv, mean_can=can, enc_ratio=eratio, den=dn, den_ratio=dr_mean, den_ratio_pooled=dr_pool,
                    cls=cls, P64a=bool(p64a), P64b=bool(p64b) if p64a else None)
open(f"{OUT}/summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(S, open(f"{OUT}/summary.json", "w", encoding="utf-8"), indent=1)
sf = f"{OUT}/sanity_sana_gemma.txt"
if os.path.exists(sf):
    L.append("\nSanity checks for the SANA bundled encoder (Amendment 1), one block per seed job (missing keys, unexpected keys, lm_head vs embed_tokens):")
    L.append(open(sf, encoding="utf-8").read())
    open(f"{OUT}/summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
