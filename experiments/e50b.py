"""E50b: the registered E50 amendment (notes/audit/PLAN_R10.md, last section).  Imports the E50 scene/encoder code unchanged.
(a) MLP probe (E42.mlp_score = E45 MLP-probe recipe, hidden 256) on the E50 box features (layer/code = E50 linear selection, recomputed
    because E50 cached no features), same splits, references, 5-shuffle shuffled-role floor; linear kappa recomputed as identity check.
(b) constructed box states through the same readout: additive [e(shape); colour one-hot] and tensor e(shape) (x) colour one-hot,
    e = whitened PCA-16 part code T of the selected (layer, code); slot order random as in E50.
(c) option-position bias from the E50 per-run JSONs (--agg).
"""
import argparse, json, os
import numpy as np
import torch
import e4_pretrained as E
import e34_relative_places as E34
import e30_diffusion_photos as E30
import e42_moved_controls as E42
import e45_occlusion as E45
import e50_binding as B

OUT = "/coc/flash10/ksingara3/compositionality-theory/experiments/results/e50b"
E50DIR = "/coc/flash10/ksingara3/compositionality-theory/experiments/results/e50"
ENCS = ["clip-h14-img", "dinov2-l", "siglip2-so400m", "qwen25vl-7b", "llava-ov-7b", "rand-clip-b32-img"]
TRAINED = ENCS[:5]


def run(name, seed, m, outdir, smoke):
    fn = os.path.join(outdir, f"{name}_s{seed}.json")
    if os.path.exists(fn):
        return
    dev = "cuda"
    sc = 0.1 if smoke else 1.0
    rng = np.random.default_rng(7500 + seed)          # identical draws to B.run
    perm = rng.permutation(24)
    pools = dict(fresh=[int(v) for v in perm[:8]], val=[int(v) for v in perm[8:12]], fit=[int(v) for v in perm[12:]])
    N = dict(fit=int(3000 * sc), val=int(600 * sc), fresh=int(1000 * sc))
    n = (N["fit"], N["val"], N["fresh"])
    S = {k: B.draw_scenes(rng, pools[k], N[k]) for k in ("fit", "val", "fresh")}
    cat = lambda j: np.concatenate([S[k][j] for k in ("fit", "val", "fresh")])
    shp, zi, pos = cat(0), cat(1), cat(2)
    nall = len(shp)
    shuf = rng.random(nall) < 0.5
    ims = [B.render_scene(shp[i], zi[i], pos[i]) for i in range(nall)]
    bx = B.boxes_of(zi, pos)
    inst = shp * len(B.SIDES) + zi
    ia, ib = inst[:, 0], inst[:, 1]
    off = np.cumsum([0, N["fit"], N["val"]])
    sp = {k: [inst[off[j]:off[j] + N[k], r] for r in (0, 1)] for j, k in enumerate(("fit", "val", "fresh"))}
    pca = [s * len(B.SIDES) + z for s in pools["fit"] for z in range(len(B.SIDES))]
    codes = {c: B.embed(m, [B.part_image(s, z, c) for s in range(24) for z in range(len(B.SIDES))], dev) for c in ("center", "full")}
    Ts = {c: {l: E30.make_T(P, pca) for l, P in cd.items()} for c, cd in codes.items()}
    Ls = sorted(codes["center"], key=lambda s: int(s[1:]))
    feats = E42.extract(m, ims, bx, shuf, dev, size=B.CANVAS)
    best = None
    for layer in Ls:
        for code in ("center", "full"):
            v = E45.lin_full(feats[("OBJr", layer)], n, Ts[code][layer], sp)["rec_val_mean"]
            if best is None or v > best[0]:
                best = (v, layer, code)
    _, layer, code = best
    X = feats[("OBJr", layer)]; T = Ts[code][layer]; P = codes[code][layer]
    lin = lambda row: (row["rec_fresh_role1"] + row["rec_fresh_role2"]) / 2
    refs = {}
    for pr in ("linear", "mlp"):
        refs[pr] = {}
        for s_ in ("ref_concat", "ref_sum"):
            Xr = np.c_[P[ia], P[ib]] if s_ == "ref_concat" else P[ia] + P[ib]
            refs[pr][s_] = lin(E45.lin_full(Xr, n, T, sp)) if pr == "linear" else E42.mean_rec(E42.mlp_score(Xr, n, T, sp, seed))

    def kap(pr, R):
        return (R - refs[pr]["ref_sum"]) / (refs[pr]["ref_concat"] - refs[pr]["ref_sum"])

    def score(Xs, pr, spp):
        row = E45.lin_full(Xs, n, T, spp) if pr == "linear" else E42.mlp_score(Xs, n, T, spp, seed)
        return kap(pr, E42.mean_rec(row)), (row["role_fresh_role1"] + row["role_fresh_role2"]) / 2

    # shuffled-role floor sets (same seeds as E50)
    sps_list = []
    for j in range(5):
        r2g = np.random.default_rng(88000 + 10 * seed + j)
        sps = {"fresh": sp["fresh"]}
        for k in ("fit", "val"):
            sw = r2g.random(N[k]) < 0.5
            sps[k] = [np.where(sw, sp[k][1], sp[k][0]), np.where(sw, sp[k][0], sp[k][1])]
        sps_list.append(sps)
    # constructed states (slot order random: shuf puts the blue object first)
    ea, eb = T[ia], T[ib]
    red, blue = np.array([1., 0.]), np.array([0., 1.])
    add_a, add_b = np.c_[ea, np.tile(red, (nall, 1))], np.c_[eb, np.tile(blue, (nall, 1))]
    ten_a, ten_b = np.c_[ea, np.zeros_like(ea)], np.c_[np.zeros_like(eb), eb]
    sw = shuf[:, None]
    cons = {"additive": np.where(sw, np.c_[add_b, add_a], np.c_[add_a, add_b]),
            "tensor": np.where(sw, np.c_[ten_b, ten_a], np.c_[ten_a, ten_b])}
    res = dict(model=name, seed=seed, layer=layer, code=code, refs=refs)
    for pr in ("linear", "mlp"):
        for tag, Xs in (("box", X),) + tuple(cons.items()):
            k_, ra = score(Xs, pr, sp)
            fl = [score(Xs, pr, s_) for s_ in sps_list]
            res[f"{tag}_{pr}"] = dict(kappa=k_, role_acc=ra, floor_kappa_mean=float(np.mean([f[0] for f in fl])),
                                      floor_kappa_max=float(np.max([f[0] for f in fl])), floor_kappa_all=[f[0] for f in fl],
                                      floor_role_acc=float(np.mean([f[1] for f in fl])))
            print(name, seed, tag, pr, "kappa", round(k_, 3), "floor", round(res[f"{tag}_{pr}"]["floor_kappa_mean"], 3), "role", round(ra, 3), flush=True)
    try:
        j = json.load(open(os.path.join(E50DIR, f"{name}_s{seed}.json")))
        res["e50_linear_kappa"] = j["kappa"]; res["e50_layer"] = j["layer"]; res["e50_code"] = j["code"]
    except Exception as e:
        res["e50_linear_kappa"] = None
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f}({v.std(ddof=1) if len(v) > 1 else 0:.3f})"


def agg(outdir):
    L = []
    P = L.append
    P("E50b: registered E50 amendment (PLAN_R10.md); mean(sd) over seeds 0-2; kappa vs floor = shuffled-role floor (5 shuffles, mean)\n")
    R = {}
    for e in ENCS:
        R[e] = [json.load(open(os.path.join(outdir, f"{e}_s{s}.json"))) for s in range(3) if os.path.exists(os.path.join(outdir, f"{e}_s{s}.json"))]
    P("(a) box features, linear vs MLP probe")
    P(f"{'encoder':20s}{'n':>2s} {'lin kappa':>14s} {'lin floor':>14s} {'MLP kappa':>14s} {'MLP floor':>14s} {'MLP flr max':>11s} {'MLP role':>14s} {'E50 lin k':>10s} layer/code")
    for e, rs in R.items():
        if not rs:
            continue
        g = lambda k, f: [r[k][f] for r in rs]
        e50 = [r["e50_linear_kappa"] for r in rs if r["e50_linear_kappa"] is not None]
        P(f"{e:20s}{len(rs):2d} {ms(g('box_linear','kappa')):>14s} {ms(g('box_linear','floor_kappa_mean')):>14s} {ms(g('box_mlp','kappa')):>14s} "
          f"{ms(g('box_mlp','floor_kappa_mean')):>14s} {max(g('box_mlp','floor_kappa_max')):11.3f} {ms(g('box_mlp','role_acc')):>14s} "
          f"{(ms(e50) if e50 else '-'):>10s} " + ",".join(f"{r['layer']}/{r['code']}" for r in rs))
    P("\n(b) constructed box states through the E50 readout (kappa, floor)")
    P(f"{'encoder':20s} {'additive lin':>14s} {'add floor':>14s} {'additive MLP':>14s} {'add floor':>14s} {'tensor lin':>14s} {'ten floor':>14s} {'tensor MLP':>14s} {'ten floor':>14s}")
    for e, rs in R.items():
        if not rs:
            continue
        g = lambda k, f: ms([r[k][f] for r in rs])
        P(f"{e:20s} {g('additive_linear','kappa'):>14s} {g('additive_linear','floor_kappa_mean'):>14s} {g('additive_mlp','kappa'):>14s} {g('additive_mlp','floor_kappa_mean'):>14s} "
          f"{g('tensor_linear','kappa'):>14s} {g('tensor_linear','floor_kappa_mean'):>14s} {g('tensor_mlp','kappa'):>14s} {g('tensor_mlp','floor_kappa_mean'):>14s}")
    P("\n(c) VLM option-position bias (E50 per-run JSONs; forced choice A/B, both option orders, 300 queries per seed)")
    for e in B.VLMS:
        js = [json.load(open(os.path.join(E50DIR, f"{e}_s{s}.json")))["behavior"] for s in range(3) if os.path.exists(os.path.join(E50DIR, f"{e}_s{s}.json"))]
        P(f"{e}: fraction answering A {ms([b['frac_pred_A'] for b in js])}; acc when gold=A {ms([b['acc_order_A'] for b in js])}, gold=B {ms([b['acc_order_B'] for b in js])}; "
          f"mean logit(A)-logit(B) {ms([b['mean_pA_margin'] for b in js])}; per seed fracA {[round(b['frac_pred_A'], 3) for b in js]}")
    P("\nRegistered reading (verbatim): MLP kappa >= 0.7 in trained encoders means the vision tower keeps the binding nonlinearly and the paper drops "
      "\"binding in the language model\" for vision; MLP kappa < 0.3 keeps the weak-form reading; between = partial.")
    P("Expected (verbatim): (b) additive near the floor, tensor near 1.")
    P("\nVerdict per trained encoder (MLP kappa, mean over seeds):")
    v = {}
    for e in TRAINED:
        if not R[e]:
            continue
        k = float(np.mean([r["box_mlp"]["kappa"] for r in R[e]]))
        v[e] = "drop (>=0.7)" if k >= .7 else "weak-form kept (<0.3)" if k < .3 else "partial (0.3-0.7)"
        fl = float(np.mean([r["box_mlp"]["floor_kappa_mean"] for r in R[e]]))
        P(f"  {e}: MLP kappa {k:.3f} (floor {fl:.3f}, excess {k - fl:.3f}) -> {v[e]}")
    vs = set(v.values())
    P("Overall: " + (list(vs)[0] if len(vs) == 1 else "mixed across encoders: " + "; ".join(f"{a}: {b}" for a, b in v.items())))
    ad = [np.mean([r["additive_linear"]["kappa"] for r in R[e]]) for e in ENCS if R[e]]
    te = [np.mean([r["tensor_linear"]["kappa"] for r in R[e]]) for e in ENCS if R[e]]
    P(f"Constructed-state expectation check: additive linear kappa across encoders {np.round(ad, 3).tolist()}, tensor linear {np.round(te, 3).tolist()}")
    open(os.path.join(outdir, "summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system"); ap.add_argument("--seeds", default="0+1+2"); ap.add_argument("--outdir", default=OUT)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--agg", action="store_true")
    a = ap.parse_args()
    E34.SMOKE = a.smoke
    E.ALPHAS = np.logspace(-3, 9, 25)
    os.makedirs(a.outdir, exist_ok=True)
    if a.agg:
        agg(a.outdir)
    if a.system:
        m, vlm = B.load_encoder(a.system, "cuda")
        del vlm
        for s in map(int, a.seeds.split("+")):
            run(a.system, s, m, a.outdir, a.smoke)
