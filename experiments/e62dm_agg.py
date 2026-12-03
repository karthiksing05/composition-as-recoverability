"""E62dm aggregation: metrics per model/condition/phrasing, summary.txt, summary.json, scoring against R13_CLASSES.md."""
import json, os, sys
OUT = "/coc/flash10/ksingara3/compositionality-theory/experiments/results/e62dm"
THR, IOU = 0.35, 0.6
MODELS = [("sd15", "SD 1.5"), ("sdxl", "SDXL"), ("pixart", "PixArt-Sigma"), ("lumina", "Lumina-Image 2.0"), ("sana", "SANA")]
tag = sys.argv[1] if len(sys.argv) > 1 else ""


def iou(b, c):
    def xy(b): return b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    p, q = xy(b), xy(c)
    iw, ih = max(0, min(p[2], q[2]) - max(p[0], q[0])), max(0, min(p[3], q[3]) - max(p[1], q[1]))
    i = iw * ih
    return i / (b[2] * b[3] + c[2] * c[3] - i + 1e-9)


def det(d, r): return d[r]["score"] >= THR


def fig_at_left(d, fig):
    """fig (A for unedited, C for edits) detected, B detected, distinct boxes, fig left of B"""
    return det(d, fig) and det(d, "B") and iou(d[fig]["box"], d["B"]["box"]) < IOU and d[fig]["box"][0] < d["B"]["box"][0]


def frac(x): return sum(x) / len(x) if x else float("nan")


R = {}
lines = []
for m, name in MODELS:
    f = f"{OUT}/{m}{tag}.json"
    if not os.path.exists(f): continue
    J = json.load(open(f, encoding="utf-8"))
    by = {(j["pair"], j["phr"], j["cond"]): j["det"] for j in J["jobs"]}
    pairs = [p["pair"] for p in J["pairs"]]
    res = {}
    # conditions: orig (fig=A), meaning (fig=C), pos (fig=C; canon pos = meaning image)
    def get(p, phr, cond): return by[(p, phr, "meaning" if (cond == "pos" and phr == "canon") else cond)]
    for cond in ("orig", "meaning", "pos"):
        fig = "A" if cond == "orig" else "C"
        r = {}
        ph = {}
        for phr in ("canon", "conv"):
            D = [get(p, phr, cond) for p in pairs]
            ph[phr] = dict(
                identity=frac([det(d, "C") and not det(d, "A") for d in D]),   # C detected, A not
                A_det=frac([det(d, "A") for d in D]), C_det=frac([det(d, "C") for d in D]), B_det=frac([det(d, "B") for d in D]),
                fig_left=frac([fig_at_left(d, fig) for d in D]),               # figure noun at its place, B kept
                fig_left_given_det=frac([fig_at_left(d, fig) for d in D if det(d, fig) and det(d, "B")]))
        r["canon"], r["conv"] = ph["canon"], ph["conv"]
        r["identity_pooled"] = frac([det(get(p, phr, cond), "C") and not det(get(p, phr, cond), "A") for p in pairs for phr in ("canon", "conv")])
        r["A_det_pooled"] = frac([det(get(p, phr, cond), "A") for p in pairs for phr in ("canon", "conv")])
        r["identity_rel_pooled"] = frac([det(get(p, phr, cond), "C") and get(p, phr, cond)["C"]["score"] > get(p, phr, cond)["A"]["score"] for p in pairs for phr in ("canon", "conv")])
        r["role_both"] = frac([all(fig_at_left(get(p, phr, cond), fig) for phr in ("canon", "conv")) for p in pairs])
        res[cond] = r
    R[m] = dict(name=name, n_pairs=len(pairs), n_skipped=len(J["skipped"]), n_drawn=J["n_drawn"], res=res,
                n_C_matches_B=sum(p["posC_matches_B"] for p in J["pairs"]))
    L = lines
    L.append(f"== {name} ({m}): {len(pairs)} pairs, {len(J['skipped'])} skipped (no C with A's token count), "
             f"{R[m]['n_C_matches_B']} pairs where C also matches B's token count (positional converse edit exact)")
    for cond, lab in (("orig", "unedited (figure = A)"), ("meaning", "meaning edit (A -> C)"), ("pos", "positional edit (first-mentioned noun -> C)")):
        r = res[cond]
        L.append(f"  {lab}")
        L.append(f"    identity (C det & A not det): pooled {r['identity_pooled']:.3f}  canon {r['canon']['identity']:.3f}  conv {r['conv']['identity']:.3f}"
                 f"   [descriptive: C det & score(C)>score(A) pooled {r["identity_rel_pooled"]:.3f}; A detected pooled {r["A_det_pooled"]:.3f}; C detected canon {r['canon']['C_det']:.3f} conv {r['conv']['C_det']:.3f}]")
        L.append(f"    role (figure at left of B, B kept): both phrasings {r['role_both']:.3f}  canon {r['canon']['fig_left']:.3f}  conv {r['conv']['fig_left']:.3f}"
                 f"   [B detected canon {r['canon']['B_det']:.3f} conv {r['conv']['B_det']:.3f}; fig-left given both detected canon {r['canon']['fig_left_given_det']:.3f} conv {r['conv']['fig_left_given_det']:.3f}]")
    L.append("")

L = ["E62dm: one-object edit on five text-to-image models (SANA added later) (R13 Phase B-DM). GroundingDINO box thr %.2f, IoU(figure,B) < %.1f." % (THR, IOU),
     "Unedited rows: figure = A; 'identity' there is C detected & A not detected (a false-positive reference; A_det is the object-kept reference).",
     "Positional edit in the canonical phrasing patches A's slot, so it is the meaning-edit image (reused). SDXL: both encoders patched, original pooled embedding kept.", ""] + lines
L.append("== Scoring against R13_CLASSES.md")
L.append("Predictions (class b, all five): identity edit PASS (pooled >= 0.70); role edit FAIL (both-phrasings role < 0.50). HIT if the observed cell matches.")
hits = 0; tot = 0
for m, name in MODELS:
    if m not in R: continue
    r = R[m]["res"]["meaning"]
    idp, rl = r["identity_pooled"], r["role_both"]
    h1 = idp >= 0.70; h2 = rl < 0.50
    L.append(f"  {name:18s} identity pooled {idp:.3f} -> {'PASS' if h1 else 'not PASS'}; predicted PASS: {'HIT' if h1 else 'MISS'}")
    L.append(f"  {name:18s} role both     {rl:.3f} -> {'FAIL' if h2 else 'not FAIL'}; predicted FAIL: {'HIT' if h2 else 'MISS'}")
    hits += h1 + h2; tot += 2
L.append(f"Total: {hits} HIT of {tot} cells.")
open(f"{OUT}/summary{tag}.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(R, open(f"{OUT}/summary{tag}.json", "w", encoding="utf-8"), indent=1)
print("\n".join(L))
