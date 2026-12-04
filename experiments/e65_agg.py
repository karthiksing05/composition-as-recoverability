"""E65 aggregation -> results/e65/summary.txt"""
import json, glob, numpy as np
R = "/coc/flash10/ksingara3/compositionality-theory/experiments/results"
emb = {"e5-mistral-7b-instruct": ("intfloat_e5-mistral-7b-instruct", "Mistral-7B-v0.1"), "gte-Qwen2-7B-instruct": ("Alibaba-NLP_gte-Qwen2-7B-instruct", "Qwen2-7B")}
def base_acc(model):
    if model == "Mistral-7B-v0.1":  # E56 pipeline == E60 causal pipeline
        fs = [f"{R}/e56/mistralai_Mistral-7B-v0.1_s{s}.json" for s in range(3)]
    else:
        fs = [f"{R}/e60/Qwen_Qwen2-7B_s{s}.json" for s in range(3)]
    out = []
    for f in fs:
        try: d = json.load(open(f, encoding="utf-8"))
        except FileNotFoundError: return None
        rows = [r for r in d["task"] if r["phrasing"] == "converse"]
        out.append(float(np.mean([(r["fig_acc"] + r["gnd_acc"]) / 2 for r in rows])))
    return out
L = []
tab = []
for name, (pre, base) in emb.items():
    L.append(f"== {name}  (base {base}) ==")
    ms = []
    for s in range(3):
        d = json.load(open(f"{R}/e65/{pre}_s{s}.json", encoding="utf-8"))
        ms.append(d)
        L.append(f"  seed {s}: n={d['n']} meaning share {d['meaning_share']:.3f}  BoW {d['bow_share']:.3f}  positional {d['pos_share']:.3f}  "
                 f"mean cos qA/qB/qC {d['mean_cos']['qA']:.3f}/{d['mean_cos']['qB']:.3f}/{d['mean_cos']['qC']:.3f}  B-top {d['share_B_top']:.3f}  C-top {d['share_C_top']:.3f}")
        L.append("    per relation: " + "; ".join(f"{r} {v['emb']:.3f}" for r, v in d["per_rel"].items()))
    m = [d["meaning_share"] for d in ms]
    ba = base_acc(base)
    L.append(f"  meaning share mean {np.mean(m):.3f} [{min(m):.3f}, {max(m):.3f}]")
    L.append(f"  base {base} converse answer acc (mean of figure/ground questions) per seed: {None if ba is None else [round(x,3) for x in ba]}"
             + ("" if ba is None else f"  mean {np.mean(ba):.3f}"))
    L.append(f"  instruction: {ms[0]['instruction']!r}")
    tab.append((name, np.mean(m), None if ba is None else np.mean(ba), [x for x in m], ba))
L.append("")
L.append("Scored table (P65: meaning share < 0.60 while base converse acc >= 0.80; 0.60-0.80 inconclusive; >= 0.80 -> run follow-up)")
for name, m, ba, ms, bas in tab:
    if ba is None: v = "base accuracy missing"
    elif m >= 0.80: v = "meaning share >= 0.80: P65 fails; follow-up registered"
    elif m < 0.60: v = "P65 HOLDS" if ba >= 0.80 else "P65 not met (base converse acc < 0.80)"
    else: v = "inconclusive"
    L.append(f"  {name:26s} meaning share {m:.3f}  base acc {ba if ba is None else round(ba,3)}  -> {v}")
open(f"{R}/e65/summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
