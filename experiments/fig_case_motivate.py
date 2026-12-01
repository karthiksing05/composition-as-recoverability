"""Introduction figure: three compact real cases of one running example, "a car to the left of a bus" (registered in
notes/audit/PLAN_R9.md section F1; every listed item is shown whatever the outcome).
a  SD 1.5, seed 0, the first listed pair (car, bus) in both phrasings, from results/f1/f1_sd15.json (f1_sd15.py: E31 generation and
   scoring).  The caption number is the count of the four listed pairs (car-bus, lamp-sofa, clock-mirror, book-plate) whose figure is
   placed on the left in both phrasings (both nouns detected, as E31).
b  Language models, the E9/E33 prompt with the 'left' relation, the same pair in both phrasings: phi-4 and Pythia-1.4b answers and the two
   nouns' log-probabilities from results/f1/f1_lm_<model>.json (f1_lm.py).
c  SigLIP so400m on a fixed-quadrant canvas (E8 BESIDE), unchanged from the earlier selection rule: the registered F1 rule could not be
   applied (car is a fitting class and bus a validation class of seed 0, not held-out), so this panel is stopped and kept as it was."""
from fig_case_common import *

W, H = 6.75, 1.95
P = Page(W, H)
# ---------------- a
F = jload(f"{RES}/f1/f1_sd15.json")
S = 1.05
P.head(0.01, 0.0, "a", "Image generation (SD 1.5, seed 0)")
for k in range(2):
    r = F["records"][k]; x = 0.01 + k * (S + 0.1)
    P.img(x, 0.2, np.asarray(Image.open(f"{RES}/f1/sd15/{r['file']}.png").convert("RGB")), S, edge=LGREY)
    for noun, col in ((r["x"], FIGC), (r["y"], GRDC)):
        d = r["det"][noun]
        if d["score"] >= F["thr"]:
            P.box(x, 0.2, S, d["box"], col)
    P.text(x, 0.2 + S + 0.04, wrap(r["caption"], 18), fs=6.2, linespacing=1.15)
    dx, dy = r["det"][r["x"]], r["det"][r["y"]]
    if r["both"]:
        t, col = f"{r['x']} {'left' if r['xfirst'] else 'right'}", OKC if r["xfirst"] else BADC
        mark(P, x + 0.01, 0.2 + S + 0.355, r["xfirst"]); P.text(x + 0.13, 0.2 + S + 0.335, t, fs=6.2, c=col, fontweight="bold")
    else:
        miss = [n for n, d in ((r["x"], dx), (r["y"], dy)) if d["score"] < F["thr"]]
        t = f"{' and '.join(miss)} not detected" if miss else "boxes overlap"
        mark(P, x + 0.01, 0.2 + S + 0.355, False); P.text(x + 0.13, 0.2 + S + 0.335, t, fs=6.2, c=BADC, fontweight="bold")
P.text(0.01, 1.70, f"Listed pairs placed correctly in\nboth phrasings: {F['n_correct_both_phrasings']} of {F['n_pairs']}", fs=6.0, c=DGREY, linespacing=1.25)

# ---------------- b
xb = 2.55
P.head(xb, 0.0, "b", "Language models")
L = dict(models={})
for fn in ("f1_lm_phi-4.json", "f1_lm_pythia-1.4b.json"):
    L["models"].update(jload(f"{RES}/f1/{fn}")["models"])
P.text(xb, 0.24, "Which object is on the left?", fs=6.2, c=DGREY, style="italic")
for k, ph in enumerate(("canonical", "converse")):
    y0 = 0.46 + k * 0.62
    row = {n: next(r for r in rs if r["phrasing"] == ph) for n, rs in L["models"].items()}
    P.text(xb, y0, next(iter(row.values()))["sentence"], fs=6.2)
    for j, (nm, lab) in enumerate((("microsoft/phi-4", "phi-4"), ("EleutherAI/pythia-1.4b", "Pythia")) if "microsoft/phi-4" in row else ()):
        r = row[nm]; y = y0 + 0.16 + j * 0.15
        mark(P, xb + 0.01, y + 0.01, r["correct"], s=0.07)
        P.text(xb + 0.13, y, f"{lab}: {r['answer']}", fs=6.0, c=OKC if r["correct"] else BADC, fontweight="bold")
        P.text(xb + 0.80, y, f"log p  car {r['logp_car']:.2f}, bus {r['logp_bus']:.2f}", fs=5.6, c=DGREY)
P.text(xb, 1.70, "Correct answer: car (the object on the left)", fs=6.0, c=DGREY)

# ---------------- c
xc = 4.62
P.head(xc, 0.0, "c", "Image–text encoder (SigLIP)")
V, ims, labels, photo = photo_loader()
names = class_names()
I = jload(f"{RES}/case/images.json")
named = lambda i: names[int(labels[i])] is not None
k_ = next(k for k, (a, b) in enumerate(I["pairs"]) if named(a) and named(b)
          and I["models"]["siglip-so400m"]["pred_role1"][k] == a and I["models"]["siglip-so400m"]["pred_role2"][k] == b)
a, b = I["pairs"][k_]; na, nb = names[int(labels[a])], names[int(labels[b])]
comp = np.asarray(V.compose("beside", photo(a), photo(b)), np.uint8)[56:168]
P.img(xc, 0.2, comp, 0.90, h=0.45, edge=LGREY)
P.text(xc, 0.70, "canvas", fs=6.0, c=DGREY)
P.text(xc + 1.05, 0.2, "probe returns", fs=6.0, c=REP, fontweight="bold")
for role, truth in ((0, a), (1, b)):
    p = I["models"]["siglip-so400m"][f"pred_role{role + 1}"][k_]
    P.img(xc + 1.05 + role * 0.5, 0.34, np.asarray(photo(p).resize((112, 112))), 0.45, edge=GREEN if p == truth else RED, lw=1.2)
P.text(xc, 0.86, "\n".join(textwrap.wrap(f"a photo of a {na} on the left and a {nb} on the right", 46)), fs=6.0, c=FIX, linespacing=1.2)
P.text(xc, 1.14, "\n".join(textwrap.wrap(f"a photo of a {nb} on the left and a {na} on the right", 46)), fs=6.0, c=LOST, linespacing=1.2)
agg = [r for s in range(3) for r in jload(f"{RES}/e17/siglip-so400m_s{s}.json") if r["rel"] in ("beside", "above")]
roles = float(np.mean([r["roles"] for r in agg]))
m = I["models"]["siglip-so400m"]
P.text(xc, 1.44, f"Matching: the correct caption beats the swapped one\nin {roles:.2f} of pairs (chance).  Probe: right photograph\nin {np.mean([m['id_role1'], m['id_role2']]):.0%} of canvases.", fs=6.0, c=DGREY, linespacing=1.25)
P.save("fig_case_motivate")
print("a:", F["n_correct_both_phrasings"], "of", F["n_pairs"])
print("c:", a, b, na, nb, "roles", roles, m["id_role1"], m["id_role2"])
print("lm", {n: [(r["answer"], round(r["logp_car"], 2), round(r["logp_bus"], 2)) for r in rs] for n, rs in L["models"].items()})
