"""E53(b)/(c), E45: occlusion readout (OBJr) at every extracted layer and both codes, with the sum reference and the
shuffled-role reference (role labels of fit/validation wholes swapped within each whole with probability .5, fixed mask,
scored on true roles of fresh wholes).  Same splits, layouts, features, codes and linear probe as e45_occlusion.run.
Selection per condition as E45: (layer, code) maximizing validation R2.  Rows for all layers give the layer curves."""
import argparse, io, json, os
import numpy as np
import torch
from PIL import Image
import e4_pretrained as E
import e8_vision as V
import e30_diffusion_photos as E30
import e34_relative_places as E34
import e42_moved_controls as E42
import e45_occlusion as O


def shuf_sp(sp):
    r = np.random.default_rng(5300)
    sp2 = dict(sp)
    for k in ("fit", "val"):
        m = r.random(len(sp[k][0])) < 0.5
        a, b = np.asarray(sp[k][0]), np.asarray(sp[k][1])
        sp2[k] = [np.where(m, b, a), np.where(m, a, b)]
    return sp2


def run(name, seed, images, labels, outdir):
    fn = os.path.join(outdir, f"{name}_s{seed}.json")
    if os.path.exists(fn):
        return
    dev = "cuda"
    rng, splits = E30.get_split(seed, labels)
    used = splits["fit"] + splits["val"] + splits["fresh"]
    pil = {i: Image.open(io.BytesIO(images[i])).convert("RGB") for i in used}
    idx = {x: j for j, x in enumerate(used)}
    pca = list(range(len(splits["fit"])))

    def sample(ns, k):
        prs = [(x, y) for x in ns for y in ns if x != y]
        return [prs[i] for i in rng.choice(len(prs), min(int(k), len(prs)), replace=False)]
    pairs = {"fit": sample(splits["fit"], 3000), "val": sample(splits["val"], 600), "fresh": sample(splits["fresh"], 1000)}
    n = tuple(len(pairs[k]) for k in ("fit", "val", "fresh"))
    allp = pairs["fit"] + pairs["val"] + pairs["fresh"]
    shuf = np.random.default_rng(9100 + seed).random(len(allp)) < 0.5
    lay = {}
    for cn, ov, s0 in (("occ", True, 9000), ("sep", False, 9500)):
        lay[cn], _ = O.draw_layouts(np.random.default_rng(s0 + seed), len(allp), ov)
    ims = {cn: [O.make_canvas(pil[x], pil[y], lay[cn][i, 0], lay[cn][i, 1]) for i, (x, y) in enumerate(allp)] for cn in lay}
    m = V.load(name, dev)
    codes = {"center": V.embed(m, [V.canvas([(pil[i], 112, (56, 56))]) for i in used], dev),
             "full": V.embed(m, [pil[i].resize((224, 224), Image.BICUBIC) for i in used], dev)}
    Ts = {cn: {l: E30.make_T(P, pca) for l, P in cd.items()} for cn, cd in codes.items()}
    sp = {k: [[idx[p[r]] for p in pairs[k]] for r in (0, 1)] for k in ("fit", "val", "fresh")}
    sp2 = shuf_sp(sp)
    ia = [idx[x] for x, _ in allp]; ib = [idx[y] for _, y in allp]
    Ls = sorted({k for k in codes["center"] if k[0] == "L" and k[1:].isdigit()}, key=lambda s: int(s[1:]))
    rows = []
    for cname in ("occ", "sep"):
        feats = E42.extract(m, ims[cname], O.boxes_of(lay[cname]), shuf, dev, size=O.CANVAS)
        for layer in Ls:
            for code in ("center", "full"):
                T = Ts[code][layer]; P = codes[code][layer]
                X = feats[("OBJr", layer)]
                mean = lambda r: (r["rec_fresh_role1"] + r["rec_fresh_role2"]) / 2
                rm = O.lin_full(X, n, T, sp); rs = O.lin_full(X, n, T, sp2)
                rsum = mean(O.lin_full(P[ia] + P[ib], n, T, sp)); rcat = mean(O.lin_full(np.c_[P[ia], P[ib]], n, T, sp))
                R, Rs = mean(rm), mean(rs)
                rows.append(dict(model=name, seed=seed, cond=cname, layer=layer, code=code, rec_val=rm["rec_val_mean"], r2=R, ref_sum=rsum,
                                 ref_concat=rcat, kappa=(R - rsum) / (rcat - rsum), r2_shuf=Rs, kappa_shuf=(R - Rs) / (rcat - Rs),
                                 role_acc=(rm["role_fresh_role1"] + rm["role_fresh_role2"]) / 2,
                                 role_acc_shuf=(rs["role_fresh_role1"] + rs["role_fresh_role2"]) / 2))
                print(name, seed, cname, layer, code, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)
        del feats
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--seeds", default="0+1+2")
    ap.add_argument("--outdir", default="/coc/flash10/ksingara3/compositionality-theory/experiments/results/e53/e45_shuf")
    ap.add_argument("--bs", type=int, default=0)
    a = ap.parse_args()
    E.ALPHAS = np.logspace(-3, 9, 25)
    if a.bs:
        import functools; E42.extract = functools.partial(E42.extract, bs=a.bs)
        import e53_smallbatch; e53_smallbatch.patch(a.bs)
    os.makedirs(a.outdir, exist_ok=True)
    images, labels = V.load_images()
    for seed in map(int, a.seeds.split("+")):
        run(a.system, seed, images, labels, a.outdir)
