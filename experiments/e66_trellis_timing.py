"""E66 pilot: TRELLIS (Trellis3R225, Chunking-Cobweb inside-outside 7d5b8227) timing on WEAVE P1. Timing only, no scoring.
Read-only imports from the Chunking-Cobweb repo via PYTHONPATH (src/ and experiments/v3/); CFG is taken from psych_segment.py and only window changes.
usage: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<CC>/src:<CC>/experiments/v3 python e66_trellis_timing.py --window 11 --data results/e66/data/seed0"""
import argparse, json, math, os, resource, sys, time
sys.dont_write_bytecode = True
import numpy as np
from psych_segment import CFG                      # noqa: E402  (read-only import)
from trellis2.trellis3_r225 import Trellis3R225    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--window", type=int, required=True); ap.add_argument("--data", required=True)
ap.add_argument("--ns", default="500,1000,2000"); ap.add_argument("--n_parse", type=int, default=200)
ap.add_argument("--max_seconds", type=float, default=2400)
a = ap.parse_args()
ns = [int(x) for x in a.ns.split(",")]
P1 = [json.loads(l)["tokens"] for _, l in zip(range(max(ns)), open(os.path.join(a.data, "P1.jsonl"), encoding="utf-8"))]
cands = []
with open(os.path.join(a.data, "tests", "M2.jsonl"), encoding="utf-8") as f:
    for l in f:
        it = json.loads(l)
        cands += [it["prefix"] + c for c in it["cands"]]
        if len(cands) >= a.n_parse:
            break
cands = cands[:a.n_parse]
cfg = dict(CFG); cfg["window"] = a.window
L = Trellis3R225(seed=0, **cfg)
res = {"window": a.window, "cfg": cfg, "learn": [], "python": sys.version.split()[0]}
t0 = time.time(); prev_t = 0.0; prev_n = 0; cum = {}
for i, toks in enumerate(P1, 1):
    L.learn(toks)
    if i in ns:
        t = time.time() - t0
        res["learn"].append(dict(n=i, cum_s=round(t, 2), s_per_exp_cum=round(t / i, 4), s_per_exp_segment=round((t - prev_t) / (i - prev_n), 4),
                                 rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)))
        prev_t, prev_n = t, i
        print(res["learn"][-1], flush=True)
    if time.time() - t0 > a.max_seconds:
        res["stopped_early_at"] = i; break
ls = res["learn"]
if len(ls) >= 2:
    x = np.log([r["n"] for r in ls]); y = np.log([r["cum_s"] for r in ls])
    b, c = np.polyfit(x, y, 1)
    res["powerlaw_exponent"] = round(float(b), 3)
    res["extrapolate_s"] = {str(N): dict(powerlaw=round(float(math.exp(c) * N ** b)), linear_last_segment=round(ls[-1]["cum_s"] + ls[-1]["s_per_exp_segment"] * (N - ls[-1]["n"])))
                            for N in (20000, 60000)}
tp = time.time(); logz = []
for q in cands:
    logz.append(L.parse(q)["logZ"])
res["parse"] = dict(n=len(cands), total_s=round(time.time() - tp, 2), s_per_seq=round((time.time() - tp) / len(cands), 4),
                    finite=int(np.sum(np.isfinite(logz))), len_mean=round(float(np.mean([len(q) for q in cands])), 1))
res["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "e66", f"trellis_timing_w{a.window}.json"), "w"), indent=1)
