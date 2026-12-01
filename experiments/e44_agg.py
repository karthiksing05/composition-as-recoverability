"""Aggregate E44: reader class x breadth x architecture, mean +- sd over seeds."""
import glob, json, os, sys
import numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else "results/e44"
runs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(d, "*_s*.json")))]
metrics = ["new", "swapped", "ctl", "selectivity"]
kinds = ["linear", "mlp16", "mlp64", "mlp256", "decoder"]
archs = sorted({r["arch"] for r in runs})
def cell(arch, kind, b, mt):
    v = [row[mt] for r in runs if r["arch"] == arch for row in r["rows"] if row["kind"] == kind and row["breadth"] == b]
    return v
summ = {}
lines = [f"E44: {len(runs)} runs ({', '.join(f'{a}:{sum(r['arch']==a for r in runs)}' for a in archs)})",
         f"{'arch':5} {'reader':8} {'br':4} " + " ".join(f"{m:>16}" for m in metrics)]
for a in archs + ["mean"]:
    for k in kinds:
        for b in ["i", "ii", "iii"]:
            row = {}
            for mt in metrics:
                v = [x for aa in (archs if a == "mean" else [a]) for x in [np.mean(cell(aa, k, b, mt))] if len(cell(aa, k, b, mt))] if a == "mean" else cell(a, k, b, mt)
                row[mt] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, n=len(v))
            summ[f"{a}|{k}|{b}"] = row
            lines.append(f"{a:5} {k:8} {b:4} " + " ".join(f"{row[mt]['mean']:7.3f}+-{row[mt]['sd']:.3f}" for mt in metrics))
# registered prediction
lines.append("")
lines.append("Registered rule: nonlinear (MLP probe or decoder) at breadth (i) beats linear at (i) by > 0.2 on new glyphs?")
pred = {}
for a in archs + ["mean"]:
    lin = summ[f"{a}|linear|i"]["new"]["mean"]
    best = max(((k, summ[f"{a}|{k}|i"]["new"]["mean"] - lin) for k in kinds[1:]), key=lambda t: t[1])
    brd = summ[f"{a}|linear|iii"]["new"]["mean"] - lin
    cls = max(summ[f"{a}|{k}|i"]["new"]["mean"] for k in kinds) - min(summ[f"{a}|{k}|i"]["new"]["mean"] for k in kinds)
    sel = max(kinds, key=lambda k: summ[f"{a}|{k}|i"]["selectivity"]["mean"])
    pred[a] = dict(best_nonlinear=best[0], gain_over_linear_at_i=best[1], held=best[1] > 0.2, breadth_effect_linear_i_to_iii=brd,
                   class_range_at_i=cls, highest_selectivity_at_i=sel)
    lines.append(f"  {a:5} best nonlinear {best[0]} gain {best[1]:+.3f} -> {'EXCEEDS 0.2 (prediction fails)' if best[1] > 0.2 else 'below 0.2'}; "
                 f"class range at (i) {cls:.3f}; linear breadth gain (i->iii) {brd:+.3f}; top selectivity at (i): {sel}")
json.dump(dict(table=summ, prediction=pred), open(os.path.join(d, "summary.json"), "w"), indent=1)
open(os.path.join(d, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
