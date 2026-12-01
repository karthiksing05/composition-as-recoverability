"""Aggregate E43 (notes/audit/PLAN_R9.md).  usage: python e43_agg.py [results/e43]
Writes summary.json and summary.txt into the results directory.

kappa for the figure/ground role (meaning roles), per phrasing (can / conv), from the probe's R2 on fresh nouns:
  kappa_sem = (rec_model - rec_ref_sum) / (rec_ref_sem - rec_ref_sum)   ceiling = semantic concatenation of the part codes
  kappa_pos = (rec_model - rec_ref_sum) / (rec_ref_pos - rec_ref_sum)   ceiling = positional blend (concat in order of mention)
all references are fitted by the same ridge procedure at the same layer and code.  Selected layer/code = highest validation R2
of the whole probe (mean over relations and over fig/gnd), per model and seed (layers below the last for the whole probe).

Registered refutation (PLAN_R9 E43): a fixed edit (slot1 or probe) with figure->C >= 0.8 and ground unchanged >= 0.8 in BOTH
phrasings while the whole's linear-probe kappa < 0.3.  "Ground unchanged" = ground-question argmax is the original ground B.
Reported for each model with the kappa of both references; the edit's numbers are pooled over relations (weights n), mean over seeds.
"""
import glob, json, os, sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results/e43"
files = sorted(f for f in glob.glob(os.path.join(d, "*_s?.json")))
runs = {}
for f in files:
    r = json.load(open(f, encoding="utf-8"))
    runs.setdefault(r["model"], []).append((os.path.relpath(f), r))
short = lambda m: m.split("/")[-1]
out, lines = {}, []
P = lambda s="": lines.append(s)


def probe_stats(r, fs, sel):
    layer, code = sel
    rows = [x for x in r["probe_rows"] if x["layer"] == layer and x["code"] == code]
    res = {}
    for tg in ("fig", "gnd"):
        res[tg] = {}
        for ph in ("can", "conv"):
            get = lambda sys_: np.mean([x[f"rec_{ph}"] for x in rows if x["system"] == sys_ and x["target"] == tg])
            m = get(fs); rs, rsem, rpos = get("ref_sum"), get("ref_sem"), get("ref_pos")
            res[tg][ph] = dict(rec=m, role=float(np.mean([x[f"role_{ph}"] for x in rows if x["system"] == fs and x["target"] == tg])),
                               kappa_sem=(m - rs) / (rsem - rs), kappa_pos=(m - rs) / (rpos - rs), ref_sum=rs, ref_sem=rsem, ref_pos=rpos)
    return res


for model, rs in runs.items():
    m = short(model)
    o = out[m] = dict(files=[f for f, _ in rs], seeds=[r["seed"] for _, r in rs], probe={}, edits={}, drops={})
    P(f"=== {m}  seeds {o['seeds']}  files {o['files']}")
    for fs, key in (("whole", "sel_whole"), ("period", "sel_period")):
        per = [probe_stats(r, fs, tuple(r[key])) for _, r in rs]
        sels = [tuple(r[key]) for _, r in rs]
        agg = {tg: {ph: {k: float(np.mean([p[tg][ph][k] for p in per])) for k in per[0][tg][ph]} for ph in ("can", "conv")} for tg in ("fig", "gnd")}
        o["probe"][fs] = dict(selected=[list(s) for s in sels], **agg)
        P(f"(a) {fs} probe, selected (layer, code) per seed {sels}")
        for tg in ("fig", "gnd"):
            for ph in ("can", "conv"):
                a = agg[tg][ph]
                P(f"    {tg} {ph:4s} role acc {a['role']:.3f}  R2 {a['rec']:.3f}  kappa_sem {a['kappa_sem']:.3f}  kappa_pos {a['kappa_pos']:.3f}   refs sum/pos/sem {a['ref_sum']:.3f}/{a['ref_pos']:.3f}/{a['ref_sem']:.3f}")
    if not any(r["edit_rows"] for _, r in rs):
        P(); continue
    # edits
    P(f"(b) edits at the whole probe's selected layer; fig->C, gnd unchanged (=B), fig answer = A, n (pooled over relations, mean over seeds)")
    for en in ("none", "slot1", "probe", "oracle"):
        o["edits"][en] = {}
        for ph in ("canonical", "converse"):
            vals = []
            for _, r in rs:
                rr = [x for x in r["edit_rows"] if x["edit"] == en and x["phrasing"] == ph]
                n = sum(x["n"] for x in rr)
                w = lambda k: sum(x[k] * x["n"] for x in rr) / n
                vals.append(dict(n=n, **{k: w(k) for k in ("fig_A", "fig_B", "fig_C", "gnd_A", "gnd_B", "gnd_C", "both_correct", "fig_C_and_gnd_B")}))
            agg = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
            agg["per_seed"] = vals
            o["edits"][en][ph] = agg
            P(f"    {en:6s} {ph:9s} fig->C {agg['fig_C']:.3f}  gnd unchanged {agg['gnd_B']:.3f}  fig=A {agg['fig_A']:.3f}  gnd->C {agg['gnd_C']:.3f}  n/seed {agg['n']:.0f}"
              + (f"  [unedited acc fig {agg['fig_A']:.3f} gnd {agg['gnd_B']:.3f} both {agg['both_correct']:.3f}]" if en == "none" else ""))
    o["drops"] = {}
    for _, r in rs:
        for x in r["drops"]:
            k = f"{x['phrasing']}"
            dd = o["drops"].setdefault(k, dict(total=0, token_count=0, first_token=0, kept=0))
            for kk in dd:
                dd[kk] += x[kk]
    P(f"    pairs dropped (summed over seeds, relations; phrasing 0=canonical): {o['drops']}")
    # registered refutation
    for kn in ("kappa_sem", "kappa_pos"):
        k_conv = o["probe"]["whole"]["fig"]["conv"][kn]
        for en in ("slot1", "probe"):
            ok = all(o["edits"][en][ph]["fig_C"] >= 0.8 and o["edits"][en][ph]["gnd_B"] >= 0.8 for ph in ("canonical", "converse"))
            ref = ok and k_conv < 0.3
            o.setdefault("refutation", {})[f"{en}|{kn}"] = dict(edit_succeeds_both=bool(ok), kappa_conv_fig=k_conv, refuted=bool(ref))
            P(f"    refutation test [{en}, {kn} converse fig = {k_conv:.3f}]: edit >=0.8/0.8 in both phrasings = {ok}; refuted = {ref}")
    P()
# a pythia-step0 control is part (a) only; nothing else to do
json.dump(out, open(os.path.join(d, "summary.json"), "w", encoding="utf-8"), indent=1)
open(os.path.join(d, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
