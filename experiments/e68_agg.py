"""E68 aggregator: split tables and normalized score from results/e68/{system}_seed{S}.json (+ W5 hook in results/e67).
usage: python e68_agg.py [--dir results/e68] [--e67 results/e67] [--seeds 0,1,2,3,4] [--out results/e68/agg]
M2_ret = M2 restricted to chunks whose level-1 retention probes (M4c) are all answered, shown next to M2.
accuracy per (split, cell) = mean over seeds of the per-seed item mean; cell = 'all' or 'k{k}_{variant}'.
normalized = (acc - max weak) / (S* - max weak), weak = W0-W6 (W5 read from e67 if present); reported only where S* - max weak >= 0.20.
"""
import argparse, glob, json, os
from collections import defaultdict
import numpy as np

WEAK = ["W0", "W1", "W2", "W3", "W3c", "W4", "W5", "W6"]
STRONG = "Sstar"


def load(dirs, seeds):
    R = defaultdict(dict)  # system -> seed -> items
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*_seed*.json"))):
            b = os.path.basename(p)
            if b.startswith("hp_"):
                continue
            j = json.load(open(p, encoding="utf-8"))
            name = j.get("system") or b.split("_seed")[0]
            if "knn" in b.lower() or "w5" in b.lower():
                name = "W5"
            if j["seed"] in seeds:
                items = j["items"]
                # Amendment 1: M2 conditional on level-1 retention = chunks whose M4c probes (their entities' P1 statements) are all answered
                if "M4c" in items and "M2" in items:
                    byc = defaultdict(list)
                    for r in items["M4c"]:
                        byc[r[3]].append(r[4])
                    keep = {c for c, v in byc.items() if all(v)}
                    items = dict(items)
                    items["M2_ret"] = [r for r in items["M2"] if r[3] in keep]
                R[name][j["seed"]] = items
    return R


def cells_of(rows):
    c = defaultdict(list)
    c["all"] = [r[4] for r in rows]
    for r in rows:
        if r[1] is not None or r[2] is not None:
            c[f"k{r[1]}_{r[2]}"].append(r[4])
    return c


def table(R):
    T = defaultdict(lambda: defaultdict(dict))  # split -> cell -> system -> (mean over seeds, nseeds)
    for sysn, bys in R.items():
        acc = defaultdict(lambda: defaultdict(list))
        for s, items in bys.items():
            for sp, rows in items.items():
                for cell, v in cells_of(rows).items():
                    acc[sp][cell].append(float(np.mean(v)))
        for sp in acc:
            for cell, v in acc[sp].items():
                T[sp][cell][sysn] = (float(np.mean(v)), len(v))
    return T


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--dir", default=os.path.join(here, "results/e68"))
    ap.add_argument("--e67", default=os.path.join(here, "results/e67"))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    R = load([a.dir] + ([a.e67] if os.path.isdir(a.e67) else []), seeds)
    T = table(R)
    out = a.out or os.path.join(a.dir, "agg")
    res, md = {}, []
    systems = sorted(R, key=lambda s: (s not in WEAK, s))
    for sp in sorted(T):
        md.append(f"\n### {sp}\n")
        cells = sorted(T[sp], key=lambda c: (c != "all", c))
        md.append("| system | " + " | ".join(cells) + " |")
        md.append("|---|" + "---|" * len(cells))
        res[sp] = {}
        for s in systems:
            row = []
            for c in cells:
                v = T[sp][c].get(s)
                row.append("" if v is None else f"{v[0]:.3f}")
                if v is not None:
                    res[sp].setdefault(c, {})[s] = dict(acc=v[0], seeds=v[1])
            md.append(f"| {s} | " + " | ".join(row) + " |")
        # normalized
        md.append("\nnormalized (acc - max weak)/(S* - max weak); blank where S* - max weak < 0.20:\n")
        md.append("| system | " + " | ".join(cells) + " |")
        md.append("|---|" + "---|" * len(cells))
        norm = {}
        for c in cells:
            weak = [T[sp][c][w][0] for w in WEAK if w in T[sp][c]]
            st = T[sp][c].get(STRONG)
            if not weak or st is None or st[0] - max(weak) < 0.20:
                continue
            den = st[0] - max(weak)
            norm[c] = {s: (T[sp][c][s][0] - max(weak)) / den for s in systems if s in T[sp][c] and s not in WEAK}
            res[sp][c]["_max_weak"] = max(weak)
        for s in systems:
            if s in WEAK:
                continue
            md.append(f"| {s} | " + " | ".join((f"{norm[c][s]:.3f}" if c in norm and s in norm[c] else "") for c in cells) + " |")
        for c in norm:
            res[sp][c]["_norm"] = norm[c]
        for c in cells:
            if c not in norm:
                res[sp][c]["_non_separating_or_missing"] = True
    json.dump(res, open(out + ".json", "w"), indent=1)
    open(out + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"wrote {out}.json / {out}.md ({len(R)} systems: {', '.join(systems)})")


if __name__ == "__main__":
    main()
