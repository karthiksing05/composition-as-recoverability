"""E63 aggregation: reuses E62dm unedited/meaning detections; adds later / later_pool (SDXL) / all. Readings fixed in PLAN_R13.md E63."""
import json, os
R = "/coc/flash10/ksingara3/compositionality-theory/experiments/results"
THR, IOU = 0.35, 0.6
MODELS = [("sd15", "SD 1.5"), ("sdxl", "SDXL"), ("pixart", "PixArt-Sigma"), ("lumina", "Lumina-Image 2.0"), ("sana", "SANA")]


def iou(b, c):
    def xy(b): return b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    p, q = xy(b), xy(c)
    iw, ih = max(0, min(p[2], q[2]) - max(p[0], q[0])), max(0, min(p[3], q[3]) - max(p[1], q[1]))
    i = iw * ih
    return i / (b[2] * b[3] + c[2] * c[3] - i + 1e-9)


def det(d, r): return d[r]["score"] >= THR
def left(d, fig): return det(d, fig) and det(d, "B") and iou(d[fig]["box"], d["B"]["box"]) < IOU and d[fig]["box"][0] < d["B"]["box"][0]
def frac(x): return sum(x) / len(x) if x else float("nan")


out, L = {}, ["E63 (exploratory): is the identity-edit miss a spread of the noun's identity into later text states? Same 50 pairs, seeds, detector (thr 0.35, IoU < 0.6) and metrics as E62dm.",
              "(i) meaning and unedited rows are the E62dm images and numbers (not regenerated). (ii) later = figure noun's tokens and every later position (incl. EOS/padding) from the donor prompt (C in A's slot).",
              "(iii) SDXL later_pool = (ii) + donor pooled embedding (plain later keeps the original pooled). (iv) all = every token state from the donor (ceiling; SDXL also takes the donor pooled).",
              "Reading (fixed): account holds where (ii) identity >= 0.70 while (i) < 0.45; fails where (ii) is within 0.10 of (i) (ii < (i) + 0.10); otherwise intermediate.", ""]
for m, name in MODELS:
    f2, f3 = f"{R}/e62dm/{m}.json", f"{R}/e63/{m}.json"
    if not (os.path.exists(f2) and os.path.exists(f3)): continue
    J2, J3 = json.load(open(f2, encoding="utf-8")), json.load(open(f3, encoding="utf-8"))
    assert [p["pair"] for p in J2["pairs"]] == [p["pair"] for p in J3["pairs"]]
    by = {(j["pair"], j["phr"], j["cond"]): j["det"] for j in J2["jobs"]}
    by.update({(j["pair"], j["phr"], j["cond"]): j["det"] for j in J3["jobs"]})
    pairs = [p["pair"] for p in J3["pairs"]]
    conds = [("orig", "unedited"), ("meaning", "(i) meaning (E62dm)"), ("later", "(ii) meaning+later"), ("later_pool", "(iii) meaning+later+pooled (SDXL)"), ("all", "(iv) all tokens (ceiling)")]
    res = {}
    L.append(f"== {name} ({m}): {len(pairs)} pairs")
    for c, lab in conds:
        if (pairs[0], "canon", c) not in by: continue
        fig = "A" if c == "orig" else "C"
        g = lambda p, ph: by[(p, ph, c)]
        r = dict(identity_pooled=frac([det(g(p, ph), "C") and not det(g(p, ph), "A") for p in pairs for ph in ("canon", "conv")]),
                 identity_canon=frac([det(g(p, "canon"), "C") and not det(g(p, "canon"), "A") for p in pairs]),
                 identity_conv=frac([det(g(p, "conv"), "C") and not det(g(p, "conv"), "A") for p in pairs]),
                 A_det=frac([det(g(p, ph), "A") for p in pairs for ph in ("canon", "conv")]),
                 C_det=frac([det(g(p, ph), "C") for p in pairs for ph in ("canon", "conv")]),
                 role_both=frac([all(left(g(p, ph), fig) for ph in ("canon", "conv")) for p in pairs]),
                 role_canon=frac([left(g(p, "canon"), fig) for p in pairs]), role_conv=frac([left(g(p, "conv"), fig) for p in pairs]))
        res[c] = r
        L.append(f"  {lab:38s} identity pooled {r['identity_pooled']:.3f} (canon {r['identity_canon']:.3f}, conv {r['identity_conv']:.3f}) [A det {r['A_det']:.3f}, C det {r['C_det']:.3f}]"
                 f"   role both {r['role_both']:.3f} (canon {r['role_canon']:.3f}, conv {r['role_conv']:.3f})")
    i, ii = res["meaning"]["identity_pooled"], res["later"]["identity_pooled"]
    reading = "HOLDS" if (ii >= 0.70 and i < 0.45) else ("FAILS" if ii < i + 0.10 else "INTERMEDIATE")
    L.append(f"  Reading for {name}: (i) {i:.3f}, (ii) {ii:.3f} -> account {reading}")
    L.append("")
    out[m] = dict(name=name, res=res, reading=reading)
open(f"{R}/e63/summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(out, open(f"{R}/e63/summary.json", "w", encoding="utf-8"), indent=1)
print("\n".join(L))
