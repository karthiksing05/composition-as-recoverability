"""E62 aggregation: Phase B (language models) of round 13. Reads results/e62/*_s{0,1,2}.json (E43 falsifier outputs),
pools over relations with weights n (as e43_agg.py), mean and range over seeds, edit score per Amendment 1 of PLAN_R13.md,
and scores the 18 predicted cells of R13_CLASSES.md (PASS >= 0.80, FAIL < 0.60, between = MISS). Reference numbers for
phi-4, Qwen3-8B, OLMo-2 7B are parsed from results/e43/summary.txt (quoted, not recomputed)."""
import json, os, re
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODELS = [("meta-llama/Llama-3.1-8B", "Llama-3.1-8B", "c", 1), ("mistralai/Mistral-7B-v0.1", "Mistral-7B", "c", 1),
          ("Qwen/Qwen2.5-7B", "Qwen2.5-7B", "c", 1), ("allenai/OLMo-2-1124-13B", "OLMo-2 13B", "c", 1),
          ("EleutherAI/pythia-6.9b", "Pythia-6.9b", "b", 1), ("gpt2-large", "GPT-2 large", "b", 1),
          ("GSAI-ML/LLaDA-8B-Base", "LLaDA-8B", "c", 2), ("google/flan-t5-xl", "Flan-T5-XL", "c", 2), ("state-spaces/mamba-2.8b-hf", "Mamba-2.8b", "b", 3)]
OPS = ("none", "slot1", "probe", "oracle"); PH = ("canonical", "converse")
PRED = {"c": {"slot1": "FAIL", "probe": "FAIL", "oracle": "PASS"}, "b": {"slot1": "FAIL", "probe": "FAIL", "oracle": "FAIL"}}
out = []; P = out.append

def seed_vals(d):
    v = {}
    for en in OPS:
        for ph in PH:
            rows = [r for r in d["edit_rows"] if r["edit"] == en and r["phrasing"] == ph]
            n = np.array([r["n"] for r in rows], float)
            v[(en, ph)] = tuple(float((np.array([r[k] for r in rows]) * n).sum() / n.sum()) for k in ("fig_C", "gnd_B"))
    return v

def ms(x):
    return f"{np.mean(x):.3f} [{np.min(x):.3f}-{np.max(x):.3f}]"

res = {}
P("E62 Phase B: E43 falsifier protocol, 3 noun seeds, unchanged. Cells: mean over seeds [min-max]; pooled over relations (weights n).")
P("fig->C = share of items whose figure answer becomes C; gnd kept = share whose ground answer stays the original ground (B).")
P("edit score = min over phrasings of min(fig->C, gnd kept), computed per seed, then mean [range].\n")
P(f"{'model':14s} {'op':7s} {'can fig->C':>22s} {'can gnd kept':>22s} {'conv fig->C':>22s} {'conv gnd kept':>22s} {'edit score':>22s}")
for repo, nick, cls, pt in MODELS:
    fs = [os.path.join(R, "e62", f"{repo.replace('/', '_')}_s{s}.json") for s in (0, 1, 2)]
    miss = [f for f in fs if not os.path.exists(f)]
    if miss:
        P(f"{nick}: MISSING {miss}"); continue
    sv = [seed_vals(json.load(open(f, encoding="utf-8"))) for f in fs]
    for en in OPS:
        cols = [ms([s[(en, ph)][i] for s in sv]) for ph in PH for i in (0, 1)]
        es = [min(min(s[(en, ph)]) for ph in PH) for s in sv]
        res[(nick, en)] = float(np.mean(es))
        P(f"{nick:14s} {en:7s} " + " ".join(f"{c:>22s}" for c in cols) + f" {ms(es):>22s}")
    P("")

P("Reference (quoted from results/e43/summary.txt, 3 seeds, same protocol; fig->C / gnd kept per phrasing; edit score = min of the four quoted shares):")
ref = open(os.path.join(R, "e43", "summary.txt"), encoding="utf-8").read().split("\n=== ")
for blk in ref:
    m = re.match(r"=*\s*(phi-4|Qwen3-8B|OLMo-2-1124-7B)\b", blk)
    if not m:
        continue
    P(f"{m.group(1)}:")
    for en in OPS:
        vals = []
        for ph in PH:
            mm = re.search(rf"^\s+{en}\s+{ph}\s+fig->C ([\d.]+)\s+gnd unchanged ([\d.]+)", blk, re.M)
            vals.append((float(mm.group(1)), float(mm.group(2))))
        P(f"  {en:7s} can fig->C {vals[0][0]:.3f} gnd kept {vals[0][1]:.3f} | conv fig->C {vals[1][0]:.3f} gnd kept {vals[1][1]:.3f} | edit score {min(min(v) for v in vals):.3f}")
P("(Paper app:falsifier quotes the same: slot1 0.60-1.00 / 0.01-0.18, probe 0.00, oracle 0.97-1.00 / 0.99 in phi-4 and Qwen3-8B, 0.60 / 0.81 in OLMo-2 7B.)\n")

def score_part(title, part):
    P(title)
    hits = tot = 0
    P(f"{'model':14s} {'class':5s} {'op':7s} {'edit':>6s} {'outcome':8s} {'predicted':9s} mark")
    for repo, nick, cls, pt in MODELS:
        if pt != part:
            continue
        for en in ("slot1", "probe", "oracle"):
            if (nick, en) not in res:
                P(f"{nick:14s} {cls:5s} {en:7s} missing"); continue
            e = res[(nick, en)]; o = "PASS" if e >= 0.8 else "FAIL" if e < 0.6 else "between"
            h = o == PRED[cls][en]; hits += h; tot += 1
            P(f"{nick:14s} ({cls})   {en:7s} {e:6.3f} {o:8s} {PRED[cls][en]:9s} {'HIT' if h else 'MISS'}")
    P(f"Hits: {hits}/{tot}\n")

score_part("Scoring against R13_CLASSES.md part 1 (Amendment 1: PASS >= 0.80, FAIL < 0.60, in between = MISS for either prediction; edit score = mean over seeds)", 1)
score_part("Scoring against R13_CLASSES.md part 2 (same thresholds; LLaDA-8B-Base, Flan-T5-XL)", 2)
score_part("Scoring against R13_CLASSES.md part 3 (same thresholds; Mamba-2.8b)", 3)
open(os.path.join(R, "e62", "summary.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
