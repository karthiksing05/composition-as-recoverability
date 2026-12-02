"""Aggregate E49 (notes/audit/PLAN_R10.md, section E49).  usage: python e49_agg.py [results/e49]
Writes summary.json and summary.txt into the results directory.

One row per model, layer, d and direction: interchange accuracy on new nouns (both role answers switch), pooled over relations
(weights n) and averaged over seeds, with the random-subspace control of the same d, the no-edit rate, and the full-state
replacement ceiling.  kappa_sem / kappa_pos: the whole probe at that layer (converse figure target, code selected by E43 for
the seed), from the same run's probe rows (same random streams as E43).
Registered reading per model (PLAN_R10, E49):
  refuted  : some (layer, d) with seed-mean interchange >= 0.8 in both directions (the model's E43 kappa at that layer < 0.3)
  stands   : interchange < 0.6 at every layer, d and direction
  partial  : otherwise
"""
import glob, json, os, sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results/e49"
short = lambda m: m.split("/")[-1]
lines, out = [], {}
P = lambda s="": lines.append(s)


def kappa(r, layer, code):
    rows = [x for x in r["probe_rows"] if x["layer"] == layer and x["code"] == code]
    res = {}
    for ks in ("sem", "pos"):
        v = []
        for tg in ("fig",):
            get = lambda s_: np.mean([x["rec_conv"] for x in rows if x["system"] == s_ and x["target"] == tg])
            m, rs, rsem, rpos = get("whole"), get("ref_sum"), get("ref_sem"), get("ref_pos")
            v.append((m - rs) / ((rsem if ks == "sem" else rpos) - rs))
        res[ks] = float(np.mean(v))
    return res


files = sorted(f for f in glob.glob(os.path.join(d, "*_s[0-9].json")))
by = {}
for f in files:
    r = json.load(open(f, encoding="utf-8"))
    by.setdefault(r["model"], []).append(r)
for model, rs in sorted(by.items()):
    rs.sort(key=lambda r: r["seed"])
    P(f"=== {short(model)}  seeds {[r['seed'] for r in rs]}  e43 selected (layer, code) {[tuple(r['sel_whole']) for r in rs]}")
    drops = {}
    for r in rs:
        for x in r["drops"]:
            k = (x.get("pset", "P1"), x["direction"], x["split"])
            a = drops.setdefault(k, dict(total=0, first_token=0, token_count=0, kept=0))
            for q in a:
                a[q] += x[q]
    for (ps, dr, sp), a in sorted(drops.items()):
        if ps == "P1":
            P(f"  pairs dropped (token-count filter; same items for every position set), direction {('canon->conv', 'conv->canon')[dr]} split {sp} (summed over seeds, relations): {a}")
    cells = {}
    for r in rs:
        for x in r["rows"]:
            cells.setdefault((x.get("pset", "P1"), tuple(x["layer_tags"]), x["layer"], x["direction"], x["kind"], x["d"]), []).append((r["seed"], x))
    rows_out = []
    P("  pset layer(tags)  d  direction     DAS    rand   none   full   [fig_sw gnd_sw]  val   kappa_sem kappa_pos")
    for ps in ("P1", "P2", "P3", "P4"):
        layers = sorted({(k[2], k[1]) for k in cells if k[0] == ps})
        for li, tg in layers:
            for dd in (1, 4, 16):
                for dr in ("canon->conv", "conv->canon"):
                    def get(kind, d_):
                        c = cells.get((ps, tg, li, dr, kind, d_))
                        if not c:
                            return None
                        n = [x["n"] for _, x in c]
                        return dict(acc=float(np.mean([x["acc"] for _, x in c])), per_seed=[x["acc"] for _, x in c],
                                    fig=float(np.mean([x["fig_switch"] for _, x in c])), gnd=float(np.mean([x["gnd_switch"] for _, x in c])),
                                    n=int(np.mean(n)), val=float(np.mean([x.get("val_acc", np.nan) for _, x in c])))
                    das, rnd, non = get("das", dd), get("rand", dd), get("none", 0)
                    c = cells.get((ps, tg, li, dr, "full", None))
                    c = [c_ for k, c_ in cells.items() if k[:4] == (ps, tg, li, dr) and k[4] == "full"]
                    ful = dict(acc=float(np.mean([x["acc"] for _, x in c[0]]))) if c else None
                    if das is None:
                        continue
                    ks = [kappa(r, li, r["sel_whole"][1]) for r in rs]
                    kap = dict(sem=float(np.mean([k["sem"] for k in ks])), pos=float(np.mean([k["pos"] for k in ks])))
                    row = dict(model=model, pset=ps, layer=li, layer_tags=list(tg), d=dd, direction=dr, das=das, rand=rnd, none=non, full=ful, kappa=kap)
                    rows_out.append(row)
                    P(f"  {ps} {li:>3}({'/'.join(tg):<10}) {dd:>2}  {dr:<12} {das['acc']:.3f}  {rnd['acc']:.3f}  {non['acc']:.3f}  {ful['acc']:.3f}   [{das['fig']:.2f} {das['gnd']:.2f}]  {das['val']:.2f}  {kap['sem']:+.2f} {kap['pos']:+.1f}  seeds {[round(a, 2) for a in das['per_seed']]}  n/seed {das['n']}")
    # registered reading (E49 amendment): thresholds apply to P2; P1, P3, P4 reported beside it
    readings, tops = {}, {}
    for ps in ("P1", "P2", "P3", "P4"):
        rp = [x for x in rows_out if x["pset"] == ps]
        best = {}
        for x in rp:
            best.setdefault((x["layer"], x["d"]), {})[x["direction"]] = x
        ok = [(k, min(v["canon->conv"]["das"]["acc"], v["conv->canon"]["das"]["acc"]), v["canon->conv"]["kappa"]["sem"])
              for k, v in best.items() if len(v) == 2]
        mx = max((x["das"]["acc"] for x in rp), default=float("nan"))
        top = max(ok, key=lambda t: t[1]) if ok else None
        if not rp:
            reading = "no rows"
        elif top and top[1] >= 0.8:
            reading = "refuted (>= 0.8 both directions at some layer and d)"
            if top[2] >= 0.3:
                reading += f"; but E43 kappa_sem at that layer = {top[2]:+.2f} >= 0.3, so the conjunctive reading is not met"
        elif mx < 0.6:
            reading = "stands (< 0.6 everywhere)"
        else:
            reading = "partial"
        if ps == "P1" and top and top[1] >= 0.8:
            reading += " [P1 only: reported as the relation word's code being causal, not a role variable]"
        readings[ps], tops[ps] = reading, (top, mx)
        P(f"  {ps}: {reading}; best both-directions min over (layer, d) = " + (f"{top[1]:.3f} at layer {top[0][0]}, d={top[0][1]}" if top else "n/a") + f"; max single-direction = {mx:.3f}")
    P(f"  REGISTERED READING (P2): {readings['P2']}")
    P()
    out[model] = dict(rows=rows_out, reading=readings["P2"], readings=readings,
                      best_both={ps: (dict(layer=t[0][0][0], d=t[0][0][1], min_acc=t[0][1], kappa_sem=t[0][2]) if t[0] else None) for ps, t in tops.items()},
                      max_single={ps: t[1] for ps, t in tops.items()}, seeds=[r["seed"] for r in rs], drops={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in drops.items()})
with open(os.path.join(d, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
with open(os.path.join(d, "summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
