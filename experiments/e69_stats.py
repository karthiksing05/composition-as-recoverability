"""E69: registered WEAVE contrasts C1-C4 (notes/audit/PLAN_R15.md, Primary contrasts + Scope at registration).

Paired cluster bootstrap: each replicate resamples the 5 seeds with replacement and, within each drawn seed, the chunk
clusters of that seed's world with replacement (items without a chunk id are their own cluster). Every system sees the
same draws, so differences are paired. "max" over a set of systems is taken inside each replicate (conservative).
One-sided p = share of replicates on the wrong side of the registered threshold. Holm over the family of five with C5
pending and placed last: step-down thresholds alpha/5, /4, /3, /2 for C1-C4.
Inputs: results/e68/final/{sys}_seed{S}.json and results/e67/{sys}_seed{S}.json, items: split -> [[id, k, variant, chunk, correct]].
"""
import json, os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SEEDS = [0, 1, 2, 3, 4]
B = int(os.environ.get("B", 4000))
ALPHA = 0.05
WEAK = ["W0", "W1", "W2", "W3", "W3c", "W4", "W5", "W6"]
NEURAL = [f"{a}-{e}-{r}" for a in ["llama", "mamba", "lstm", "mlp", "slot"] for e in ["frozen", "trained"] for r in ["plain", "ewc"]]


def path(sysname, s):
    for d in ("e68/final", "e67"):
        p = os.path.join(ROOT, d, f"{sysname}_seed{s}.json")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{sysname} seed {s}")


_cache = {}
def items(sysname, s, split):
    key = (sysname, s)
    if key not in _cache:
        _cache[key] = json.load(open(path(sysname, s)))["items"]
    its = _cache[key]
    if split == "E" and "E" not in its:
        split = "E_das"
    return its[split]


def cell_table(systems, split, k=None, variant=None):
    """Per seed: cluster ids (union over systems) and S x C matrices of correct-sums and counts."""
    out = {}
    for s in SEEDS:
        per = {}
        for sy in systems:
            d = {}
            for row in items(sy, s, split):
                _id, kk, vv, ch, c = row
                if k is not None and kk != k:
                    continue
                if variant is not None and vv != variant:
                    continue
                cl = ch if ch is not None else _id
                a = d.setdefault(cl, [0.0, 0])
                a[0] += c; a[1] += 1
            per[sy] = d
        cls = sorted(set().union(*[set(d) for d in per.values()]))
        idx = {c: i for i, c in enumerate(cls)}
        S = np.zeros((len(systems), len(cls))); N = np.zeros_like(S)
        for i, sy in enumerate(systems):
            for c, (sm, n) in per[sy].items():
                S[i, idx[c]] = sm; N[i, idx[c]] = n
        out[s] = (S, N)
    return out


def boot(tab, nsys, rng, draws):
    """Point estimate and B replicate accuracies, shape (B+1, nsys); row 0 = observed."""
    res = np.zeros((B + 1, nsys))
    S_obs = sum(tab[s][0].sum(1) for s in SEEDS); N_obs = sum(tab[s][1].sum(1) for s in SEEDS)
    res[0] = S_obs / np.maximum(N_obs, 1)
    for b in range(B):
        sd, cd = draws[b]
        sm = np.zeros(nsys); n = np.zeros(nsys)
        for j, s in enumerate(sd):
            S, N = tab[s]
            ci = cd[j]
            sm += S[:, ci].sum(1); n += N[:, ci].sum(1)
        res[b + 1] = sm / np.maximum(n, 1)
    return res


def make_draws(tab, rng):
    draws = []
    for b in range(B):
        sd = rng.choice(SEEDS, size=len(SEEDS), replace=True)
        cd = [rng.integers(0, tab[s][0].shape[1], size=tab[s][0].shape[1]) for s in sd]
        draws.append((sd, cd))
    return draws


def run(label, systems, split, k=None, variant=None, seed=0):
    tab = cell_table(systems, split, k, variant)
    rng = np.random.default_rng(seed)
    draws = make_draws(tab, rng)
    return boot(tab, len(systems), rng, draws)


def ci(x):
    return [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]


def main():
    R = {}
    # C1: S* - max weak, M2 k4 new
    sy = ["Sstar"] + WEAK
    a = run("C1", sy, "M2", 4, "new", seed=1)
    d = a[:, 0] - a[:, 1:].max(1)
    R["C1"] = dict(stat="S* - max weak (W0-W6), M2 k4 new", obs=round(float(d[0]), 3), ci95=ci(d[1:]),
                   p=float(np.mean(d[1:] <= 0.20)), thr=">= 0.20",
                   per_system={s: round(float(a[0, i]), 3) for i, s in enumerate(sy)})
    # C2: S* - best neural without replay, M2 k4 new
    sy = ["Sstar"] + NEURAL
    a = run("C2", sy, "M2", 4, "new", seed=2)
    best = a[:, 1:].max(1); d = a[:, 0] - best
    per = {s: round(float(a[0, i]), 3) for i, s in enumerate(sy)}
    arch_gap = {}
    for arch in ["llama", "mamba", "lstm", "mlp", "slot"]:
        cols = [i for i, s in enumerate(sy) if s.startswith(arch + "-")]
        g = a[:, 0] - a[:, cols].max(1)
        arch_gap[arch] = dict(obs=round(float(g[0]), 3), ci95=ci(g[1:]), p=float(np.mean(g[1:] <= 0.20)))
    R["C2"] = dict(stat="S* - max neural (no replay, plain/EWC, both embeddings), M2 k4 new", obs=round(float(d[0]), 3),
                   ci95=ci(d[1:]), p=float(np.mean(d[1:] <= 0.20)), thr=">= 0.20", best_neural_obs=round(float(best[0]), 3),
                   per_system=per, per_architecture_exploratory=arch_gap)
    # C3 / C4: absolute thresholds
    for name, split in (("C3", "U"), ("C4", "E")):
        sy = ["Sstar"] + NEURAL
        a = run(name, sy, split, seed=3 if name == "C3" else 4)
        mx = a[:, 1:].max(1); st = a[:, 0]
        fail = (mx[1:] >= 0.60) | (st[1:] < 0.90)
        R[name] = dict(stat=f"{split}: max neural < 0.60 and S* >= 0.90", max_neural_obs=round(float(mx[0]), 3),
                       max_neural_ci95=ci(mx[1:]), sstar_obs=round(float(st[0]), 3), sstar_ci95=ci(st[1:]),
                       p=float(np.mean(fail)), per_system={s: round(float(a[0, i]), 3) for i, s in enumerate(sy)})
    # Holm with C5 pending, placed last
    order = sorted(["C1", "C2", "C3", "C4"], key=lambda c: R[c]["p"])
    thr = [ALPHA / 5, ALPHA / 4, ALPHA / 3, ALPHA / 2]
    stop = False
    for c, t in zip(order, thr):
        R[c]["holm_threshold"] = t
        ok = (not stop) and R[c]["p"] < t
        R[c]["verdict"] = "HOLDS" if ok else ("inconclusive (Holm stop)" if stop else "inconclusive")
        if not ok:
            stop = True
    R["_meta"] = dict(B=B, alpha=ALPHA, note="p = bootstrap share on the wrong side of the threshold; C5 pending (TRELLIS held)")
    out = os.path.join(ROOT, "e69", "contrasts.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(R, open(out, "w"), indent=1)
    for c in ["C1", "C2", "C3", "C4"]:
        r = R[c]
        print(c, r["stat"]); print("   ", {k: v for k, v in r.items() if k not in ("stat", "per_system", "per_architecture_exploratory")})
    print("C2 per architecture (exploratory):", json.dumps(R["C2"]["per_architecture_exploratory"]))


if __name__ == "__main__":
    main()
