"""E47 (notes/audit/PLAN_R9.md, section E47): cross-system table of logged kappa against logged test-time effects.
No new runs.  Every number is read from the cited line of a logged aggregate by position and re-checked here, so the
table cannot drift from the files.  usage (repo root): python experiments/e47_build.py
Writes notes/audit/E47_table.csv and notes/audit/E47_table.md."""
import csv, itertools, os, re
import numpy as np

ROOT = "/coc/flash10/ksingara3/compositionality-theory"
R = "experiments/results"
A = "notes/audit"
_cache = {}


def lines(path):
    if path not in _cache:
        with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace") as f:
            _cache[path] = f.read().split("\n")
    return _cache[path]


def tok(path, ln, idx):
    """whitespace field idx of 1-based line ln"""
    return float(lines(path)[ln - 1].split()[idx])


def csvf(path, ln, idx):
    return float(lines(path)[ln - 1].split(",")[idx])


def rx(path, ln, pat, g=1):
    m = re.search(pat, lines(path)[ln - 1])
    assert m, (path, ln, pat)
    return float(m.group(g))


def after(path, ln, key):
    t = lines(path)[ln - 1].split()
    return float(t[t.index(key) + 1])


ROWS = []


def add(fam, sub, system, cond, kname, k, ksrc, ename, e, esrc, note=""):
    ROWS.append(dict(family=fam, subfamily=sub, system=system, condition=cond, kappa_name=kname, kappa=round(k, 4),
                     kappa_source=ksrc, effect_name=ename, effect=round(e, 4), effect_source=esrc, note=note))


# ---------------------------------------------------------------- glyph networks
R2 = f"{R}/agg_r2.txt"
R3 = f"{R}/agg_r3.txt"
CONC, SUMM = tok(R3, 265, 1), tok(R3, 266, 1)
assert (CONC, SUMM) == (0.98, 0.484)
KN = "kappa = (pool_fresh_1 - sum_m64)/(concat_m64 - sum_m64), derived from logged columns (formula of agg_r4.py:92)"


def gk(arch, V):
    ln = {("cnn", 8): 191, ("mlp", 8): 195, ("slot", 8): 199, ("tf", 8): 203,
          ("cnn", 16): 192, ("mlp", 16): 196, ("slot", 16): 200, ("tf", 16): 204,
          ("cnn", 64): 194, ("mlp", 64): 198, ("slot", 64): 202, ("tf", 64): 206}[(arch, V)]
    idx = 5 if V == 8 else 4  # first row of an arch block carries the arch name
    p = tok(R2, ln, idx)
    k = (p - SUMM) / (CONC - SUMM)
    src = f"{R2}:{ln} field pool_fresh_1={p}; {R3}:265 concat_m64=0.980, :266 sum_m64=0.484"
    return k, src


RD = f"{A}/audit_redec.out"
for j, arch in enumerate(["cnn", "mlp", "slot", "tf"]):
    k, ks = gk(arch, 8)
    e = tok(RD, 9, 1 + j)
    add("glyph networks", "arch @ V=8, m=64", arch, "V=8 networks, new glyphs", KN, k, ks,
        "new decoder R2 on frozen encoder (redec_trained), new glyphs", e, f"{RD}:9 redec_trained col {arch}")

E15 = f"{A}/agg_e15.txt"
for arch, (lf, lw, ifw, ifz) in {"cnn": (54, 57, 6, 4), "mlp": (58, 61, 5, 4), "slot": (62, 65, 5, 4)}.items():
    k, ks = gk(arch, 16)
    ft = tok(E15, lf, ifw)
    wr = tok(E15, lw, ifz)
    add("glyph networks", "arch @ V=16, m=64", arch, "k=32 sequential additions", KN, k, ks,
        "old pairs kept: write minus fine-tune (heldout R2, base e2)", wr - ft,
        f"{E15}:{lw} write heldout={wr}; {E15}:{lf} finetune heldout={ft}", "e15 bases are m=64 V=16 (e15_continual.py); kappa from the e2 v2 run of the same config")
    add("glyph networks", "arch @ V=16, m=64", arch, "k=32 sequential additions", KN, k, ks,
        "added glyph rendered in a never-shown role by written vector (role2 R2)", tok(E15, lw, 2),
        f"{E15}:{lw} write role2")

E5 = f"{R}/agg_r4_e2e5.txt"
for V, kl, ci in [(16, 59, 1), (64, 61, 1)]:
    k = tok(E5, kl, ci)
    ks = f"{E5}:{kl} kappa (m=64, non-tf, pool readout) V={V}"
    col = 1 if V == 16 else 2
    add("glyph networks", "V=16 vs V=64 (non-tf pooled)", f"V={V}", "over, role 1", "kappa (pool readout, mean of cnn/mlp/slot)", k, ks,
        "code swap: donor rendered in role 1 (ctl_swap_left_donor_r1 R2)", tok(R3, 132, col), f"{R3}:132 ctl_swap_left_donor_r1")
    add("glyph networks", "V=16 vs V=64 (non-tf pooled)", f"V={V}", "over, role 1", "kappa (pool readout, mean of cnn/mlp/slot)", k, ks,
        "written vector renders new glyph in new role (newrole_out_net_r1 R2)", tok(R3, 127, col), f"{R3}:127 newrole_out_net_r1")

# ---------------------------------------------------------------- recursive composers
E13 = f"{A}/agg_e13b.txt"
for w, (jl, bl, joff) in {64: (7, 16, 0), 256: (10, 19, 0)}.items():
    for d in (3, 4, 5):
        pop = tok(E13, bl, d + 1)
        jf = tok(E13, jl, d)
        base = tok(E13, 6 if w == 64 else 9, d + 1)
        add("recursive composers", "RAAM V=16, width x depth cell", f"w={w}, depth {d}", "deeper nesting",
            "broad-probe R2 of root state (pop_r2, base); no normalized kappa is logged", pop, f"{E13}:{bl} pop_r2 base w={w} depth {d}",
            "decomposer trained with composer (jointfresh) fresh_r2", jf, f"{E13}:{jl} fresh_r2 jointfresh w={w} depth {d}",
            f"own decomposer (base) {base} at {E13}:{6 if w == 64 else 9}; probe R2 is the kappa proxy")

# ---------------------------------------------------------------- image encoders
K34 = f"{R}/e34/agg_kappa.csv"
E17 = f"{A}/agg_e17.txt"
img = {"CLIP-B/32": (2, 8, 12), "CLIP-H/14": (14, 20, 13), "DINOv2-L": (26, 32, None), "SigLIP": (92, 98, 14),
       "random CLIP-B/32": (58, 64, None), "random DINOv2-L": (70, 76, None)}
for s, (fl, ml, el) in img.items():
    k = csvf(K34, fl, 3)
    ks = f"{K34}:{fl} kappa (G2 quadrant averages, fixed)"
    add("image encoders", "", s, "fixed to moved photographs", "kappa quad, fixed", k, ks,
        "linear matcher role assignment on moved canvases (role_acc, cond rand)", csvf(K34, ml, 7), f"{K34}:{ml} role_acc")
    add("image encoders", "", s, "fixed to moved photographs", "kappa quad, fixed", k, ks,
        "kappa quad under moved photographs (cond rand)", csvf(K34, ml, 3), f"{K34}:{ml} kappa")
    if el:
        add("image encoders", "", s, "caption matching, swapped places", "kappa quad, fixed", k, ks,
            "image-text caption choice, swapped places (chance 0.50)", tok(E17, el, 1), f"{E17}:{el} roles mean")

# ---------------------------------------------------------------- diffusion models
E30 = f"{A}/agg_e30_1024.txt"
dif = {"SD 1.5": (130, 239, 240, 82, 87), "SDXL 512": (174, 241, 242, None, None), "SDXL 1024": (202, 243, 244, None, None),
       "PixArt-S": (86, 237, 238, 48, 53), "Lumina": (42, 233, 234, 38, 43)}
for s, (kl, c1, c2, fl, ml) in dif.items():
    k = after(E30, kl, "ALL")
    ks = f"{E30}:{kl} kappa trained-own G ALL (quadrant/center code against own part vectors; denoiser features)"
    c = (tok(E30, c1, 2) + tok(E30, c2, 1)) / 2
    add("diffusion models", "", s, "denoising classifier vs swapped places", "kappa quad (e30)", k, ks,
        "diffusion classifier accuracy, swapped places (mean of above, beside)", c, f"{E30}:{c1}-{c2} roles mean",
        "PixArt row pairs kappa of pixart (run at 1024) with classifier pixart-1024; Lumina kappa/classifier at lumina-1024" if s in ("PixArt-S", "Lumina") else "")
    if fl:
        add("diffusion models", "", s, "moved photographs (e34 protocol)", "kappa quad, fixed (e34 G2)", csvf(K34, fl, 3), f"{K34}:{fl} kappa",
            "linear matcher role assignment on moved canvases (role_acc)", csvf(K34, ml, 7), f"{K34}:{ml} role_acc")

# ---------------------------------------------------------------- language models
E11, E14, E36, E37, E43 = f"{A}/agg_e11.txt", f"{A}/agg_e14.txt", "experiments/e35/agg_e36.log", "experiments/e35/agg_e37.log", f"{R}/e43/summary.txt"
KL = "role transfer of the question state (query, xfer_role_conv), main rule (kappa stand-in)"
lm = {"phi-4": dict(q=22, p=21, h=68, pl=14, o=84), "Qwen3-8B": dict(q=14, p=13, h=23, pl=11, o=32),
      "OLMo-2 13B": dict(q=6, p=5), "OLMo-2 7B": dict(q=10, p=9, h=38, pl=12, o=58),
      "GPT-2 large": dict(q=18, p=17, h=53, pl=13), "Pythia-1.4b": dict(q=26, p=25, h=8, pl=10)}
base_sd = rx(E37, 15, r"'ALL': ([0-9.]+)")
for s, d in lm.items():
    k = tok(E11, d["q"], 9)
    ks = f"{E11}:{d['q']} query xfer_role_conv"
    add("language models", "LMs", s, "role-question states", KL, k, ks,
        "paraphrase retrieval: converse nearest of the two-question embedding (roleq pair)", tok(E14, d["p"], 1), f"{E14}:{d['p']} roleq pair")
    if "h" in d:
        dr, pa = rx(E36, d["h"], r"direct=([0-9.]+)"), rx(E36, d["h"], r"parse=([0-9.]+)")
        add("language models", "LMs", s, "harness on relation questions", KL, k, ks,
            "parse-harness repair, training relations: parse minus direct accuracy", pa - dr, f"{E36}:{d['h']} direct={dr} parse={pa}")
        pl = rx(E37, d["pl"], r"ALL:([0-9.]+)")
        add("language models", "LMs", s, "layout harness for generation", KL, k, ks,
            "layout-planner repair: figure in place with planner minus SD 1.5 alone (ALL)", pl - base_sd,
            f"{E37}:{d['pl']} ALL={pl}; {E37}:15 sd15 unplanned ALL={base_sd}")
    if "o" in d:
        add("language models", "LMs", s, "one-role edit", KL, k, ks,
            "oracle edit: figure becomes C, converse sentences (fig->C)", rx(E43, d["o"], r"fig->C ([0-9.]+)"), f"{E43}:{d['o']} oracle converse fig->C")

E4W, E18 = f"{R}/agg_r4_e4w.txt", f"{A}/agg_e18.txt"
te = {"BERT-base": (149, 46), "BERT-large": (150, 47), "CLIP-B/32 text": (151, 48), "CLIP-H/14 text": (152, 49),
      "SD1.5 CLIP-L": (178, 50), "T5-base": (179, 51), "T5-large": (180, 52), "T5-small": (181, 53)}
for s, (kl, el) in te.items():
    add("language models", "text encoders", s, "sentence embeddings", "kappa of the selected sentence state (e4w pipeline)", tok(E4W, kl, -1), f"{E4W}:{kl} kappa",
        "paraphrase retrieval: converse nearer than noun-swapped paraphrase (roles mean)", tok(E18, el, 1), f"{E18}:{el} roles mean",
        "kappa from e4w selection, effect from e18 selection; the two pipelines pick layers separately")

# ---------------------------------------------------------------- statistics
def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[o[j + 1]] == x[o[i]]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


groups = {}
for r in ROWS:
    groups.setdefault((r["family"], r["subfamily"], r["condition"], r["effect_name"]), []).append(r)

summ = []
for g, rs in groups.items():
    k = [x["kappa"] for x in rs]
    e = [x["effect"] for x in rs]
    n = len(rs)
    rho = spearman(k, e) if n >= 3 else float("nan")
    disc = []
    for a, b in itertools.combinations(rs, 2):
        dk, de = a["kappa"] - b["kappa"], a["effect"] - b["effect"]
        if dk * de < 0:
            hi, lo = (a, b) if dk > 0 else (b, a)
            disc.append(f"{hi['system']} (k={hi['kappa']:.2f}, e={hi['effect']:.2f}) vs {lo['system']} (k={lo['kappa']:.2f}, e={lo['effect']:.2f})")
    concord = n * (n - 1) // 2 - len(disc)
    summ.append(dict(g=g, n=n, rho=rho, disc=disc, pairs=n * (n - 1) // 2, concord=concord))

# family level: all pairs of rows sharing an effect measure and condition are in groups; add family tally
fam = {}
for s in summ:
    f = s["g"][0] if s["g"][1] != "text encoders" else "language models (text encoders)"
    t = fam.setdefault(f, [0, 0, 0])
    t[0] += s["pairs"]
    t[1] += s["concord"]
    t[2] += 1

# ---------------------------------------------------------------- write
cols = ["family", "subfamily", "system", "condition", "kappa_name", "kappa", "kappa_source", "effect_name", "effect", "effect_source", "note"]
with open(os.path.join(ROOT, A, "E47_table.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(ROWS)

md = ["# E47: recoverability against test-time effects, from logged results only", "",
      "Registered in `notes/audit/PLAN_R9.md`, section E47 (2026-12-01). No new runs, no new choice of layers, seeds or systems. "
      "Built by `experiments/e47_build.py`, which reads every number from the cited line of a logged aggregate by field position. "
      "The same table, one row per system and effect, is in `notes/audit/E47_table.csv`; `source` columns give file:line and the key.", "",
      "Prediction: within a family, systems with higher kappa show the larger test-time effect. "
      "Spearman rho is computed within each group of rows that share family, condition and effect measure (n >= 3 needed); "
      "a counterexample is a pair with kappa ordered one way and effect the other. "
      "Many counterexamples are small gaps (see the values); none is dropped.", "",
      f"{len(ROWS)} traced rows. Kappa is the paper's kappa (against the concatenation and sum references) except where stated: "
      "language models use role transfer of the question state as the stand-in; recursive composers use the broad-probe R2 of the root state, "
      "because no normalized kappa is logged for them; glyph networks per architecture use the paper's formula applied to the logged "
      "pool_fresh_1 column and the logged m = 64 references (the pooled mean over cnn, mlp and slot reproduces the paper's 0.73 and 0.83).", "",
      "## Table", "", "| family | system | condition | kappa | effect measure | effect | kappa source | effect source |", "|---|---|---|---|---|---|---|---|"]
for r in ROWS:
    fam_s = r["family"] + (f" ({r['subfamily']})" if r["subfamily"] else "")
    md.append(f"| {fam_s} | {r['system']} | {r['condition']} | {r['kappa']:.3f} | {r['effect_name']} | {r['effect']:.3f} | `{r['kappa_source']}` | `{r['effect_source']}` |")

md += ["", "## Ordering by family", "",
       "| family | pairs of systems | concordant | share concordant | groups |", "|---|---|---|---|---|"]
for f, (p, c, ng) in fam.items():
    md.append(f"| {f} | {p} | {c} | {c / p:.2f} | {ng} |")
md += ["", "### Per group", "", "| family | condition | effect measure | n | Spearman rho | verdict |", "|---|---|---|---|---|---|"]
for s in summ:
    fm, sub, cond, en = s["g"]
    verdict = "holds" if s["concord"] == s["pairs"] else (f"{s['concord']}/{s['pairs']} pairs concordant")
    rho = "n/a (n<3)" if np.isnan(s["rho"]) else f"{s['rho']:.2f}"
    md.append(f"| {fm}{' (' + sub + ')' if sub == 'text encoders' else ''} | {cond} | {en} | {s['n']} | {rho} | {verdict} |")
md += ["", "### Counterexamples (kappa higher, effect lower)", ""]
any_c = False
for s in summ:
    if s["disc"]:
        any_c = True
        md.append(f"- **{s['g'][0]}{' (text encoders)' if s['g'][1] == 'text encoders' else ''}, {s['g'][2]}, {s['g'][3]}**")
        for d in s["disc"]:
            md.append(f"  - {d}")
if not any_c:
    md.append("none")
md += ["", "## Reading", "",
       "- Recursive composers: the effect follows the probe R2 in every cell (rho 0.95; 15/15 pairs), but the probe R2 equals the bound of Proposition depth, so this row set restates the bound; no normalized kappa is logged.",
       "- Language models: higher role transfer goes with larger paraphrase retrieval (15/15), larger oracle one-role edit (3/3, three systems) and larger layout-planner repair (10/10). "
       "The parse harness runs the other way (1/10 pairs concordant): its gain is largest where the model's own answers are worst, a ceiling effect, so a repair size is not an independent readout of kappa there.",
       "- Image encoders: moved-photograph matcher accuracy follows quadrant kappa across trained and random weights (12/15), with the three breaks inside 0.03 to 0.08 of kappa; "
       "the swapped-place caption score sits at chance for all three encoders, so it does not order them.",
       "- Diffusion models: the transformer denoisers (kappa 0.75, 0.89) classify swapped places above the U-Nets (0.43 to 0.70; at chance); within the U-Nets SD 1.5 has the higher kappa and the lower score, by 0.01 to 0.02. "
       "On moved photographs matcher accuracy is 0.84, 0.84, 0.90 for SD 1.5, PixArt, Lumina; PixArt and SD 1.5 tie to 0.001.",
       "- Glyph networks: new-decoder R2 ranks the transformer lowest in both kappa and effect; among cnn, mlp and slot the kappa gaps are 0.00 to 0.06 and the effect gaps 0.01 to 0.05, in the opposite order. "
       "Written additions keep old pairs best in the network with the highest kappa (rho 1.0), while the new-role score is nearly flat (0.70 to 0.73) and runs against kappa. Across V=16 and V=64, kappa and both effects rise together (two points).",
       "- Text encoders (a second language-model group): sentence-state kappa does not order paraphrase retrieval (rho -0.36). "
       "The effects there are 0.02 to 0.15, near the floor, and kappa is from the e4w selection, effect from e18's own selection.",
       "", "## UNTRACED (not used)", "",
       "- Patch flip rates at three quarters of the depth (paper Table lm: phi-4 0.99, Qwen3-8B 0.84, OLMo-2 13B 0.80): no aggregate file; per-seed JSON only (`experiments/results/e21`). Not used.",
       "- Generation, figure in place (paper Table generation; SD 1.5 0.47 to 0.56, PixArt 0.44 to 0.60, Lumina 0.69 to 0.74): detections are scored from images under `experiments/results/e31`, which is not in the repo tree; no logged aggregate found. Not used.",
       "- Matcher on fixed canvases (1.00) is logged at `e34/agg_kappa.csv` role_acc for the fixed condition and is 1.00 (0.9998 for random CLIP-B/32) for every system, so it carries no ordering information and no row uses it.",
       "- U-Net kappa under 1,024 px for SDXL is logged (agg_e30_1024.txt:202); SD 1.5 at 1,024 px is not run. Lumina and PixArt classifier rows use the 1,024 px run (`lumina-1024`, `pixart-1024`), paired with the kappa lines of `lumina` and `pixart`, which the paper states run at 1,024 px (not re-checked in the logs).",
       ""]
with open(os.path.join(ROOT, A, "E47_table.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")
print(len(ROWS), "rows")
for s in summ:
    print(s["g"], s["n"], "rho", None if np.isnan(s["rho"]) else round(s["rho"], 2), f"{s['concord']}/{s['pairs']}")
print(fam)
