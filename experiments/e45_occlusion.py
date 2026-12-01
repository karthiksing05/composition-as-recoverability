"""E45: roles that position cannot carry (occlusion).  Design: notes/audit/PLAN_R9.md section E45.

Canvas CANVAS x CANVAS (448), two PH x PH (64) photographs at independent random positions whose overlap is a fixed
fraction of the box area in [OV_LO, OV_HI] = [0.20, 0.40].  Figure = the occluder, drawn on top; ground = the occluded one.
Placement draws the two top-left corners iid uniform and keeps pairs in the overlap range, so the two boxes are
exchangeable and the figure's absolute position, relative position and slot order carry no role information.
Control "sep": same pairs and probe, the boxes do NOT overlap (rejection on zero overlap), figure = the first box (arbitrary).
Readout: box features pooled in each photograph's full box, random slot order (E34's OBJr), E34's part codes / splits /
references; layer and code chosen per condition on validation photographs (linear probe, mean val R2).
Linear probe = E34.probe (E4 ridge, penalty on validation); MLP probe = E42.mlp_score.  Matcher = joint assignment by
the fixed linear probe: its (figure, ground) outputs are matched to the two true part codes.
Position-only control: MLP on both boxes' absolute coordinates (slot order) predicting which slot is the figure,
and ctl_absx (E42's constructed state: part code + fixed random projection of the box coordinates) through the same probes.
Own judgment (CLIP, SigLIP): "a photo of a x in front of a y" vs the swapped caption on the occlusion canvases of fresh pairs.
"""
import argparse, io, json, os
import numpy as np
import torch
from PIL import Image
import e4_pretrained as E
import e8_vision as V
import e30_diffusion_photos as E30
import e34_relative_places as E34
import e42_moved_controls as E42
import e17_encoder_behavior as E17

CANVAS, PH = E34.CANVAS, E34.PH
OV_LO, OV_HI = 0.20, 0.40
SMOKE = False
CAP_MODEL = {"clip-b32-img": "clip-b32", "clip-h14-img": "clip-h14", "siglip-so400m": "siglip-so400m"}


def draw_layouts(rng, n, overlap):
    """returns (n, 2, 2) integer top-left corners (figure first) and the overlap fractions."""
    out, fr = [], []
    got = 0
    while got < n:
        c = rng.integers(0, CANVAS - PH + 1, size=(8192, 2, 2))
        du = np.abs(c[:, 0, 0] - c[:, 1, 0]); dv = np.abs(c[:, 0, 1] - c[:, 1, 1])
        f = np.maximum(0, PH - du) * np.maximum(0, PH - dv) / PH ** 2
        ok = (f >= OV_LO) & (f <= OV_HI) if overlap else (f == 0)
        out.append(c[ok]); fr.append(f[ok]); got += int(ok.sum())
    return np.concatenate(out)[:n], np.concatenate(fr)[:n]


def make_canvas(a, b, pa, pb):  # a = figure, drawn last (on top)
    c = Image.new("RGB", (CANVAS, CANVAS), V.BG)
    c.paste(b.resize((PH, PH), Image.BICUBIC), (int(pb[0]), int(pb[1])))
    c.paste(a.resize((PH, PH), Image.BICUBIC), (int(pa[0]), int(pa[1])))
    return c


def boxes_of(c):
    S = float(CANVAS)
    return [[[p[0] / S, p[1] / S, (p[0] + PH) / S, (p[1] + PH) / S] for p in pr] for pr in c]


def r2n(p, t):
    return float(1 - ((p - t) ** 2).sum() / ((t - t.mean(0)) ** 2).sum())


def lin_full(X, n, T, sp):
    X = torch.as_tensor(np.asarray(X))
    tg = [dict(ytr=T[sp["fit"][r]], yv=T[sp["val"][r]]) for r in (0, 1)]
    pr = E34.probe(X, n, tg)
    row = {}
    P = {}
    for r in (0, 1):
        a, pv, pf = pr[r]; tag = f"role{r + 1}"
        y = T[sp["fresh"][r]]; yo = T[sp["fresh"][1 - r]]
        row[f"rec_val_{tag}"] = r2n(pv, T[sp["val"][r]]); row[f"rec_fresh_{tag}"] = r2n(pf, y)
        row[f"role_fresh_{tag}"] = float((((pf - y) ** 2).sum(1) < ((pf - yo) ** 2).sum(1)).mean())
        P[r] = pf
    a0, b0 = T[sp["fresh"][0]], T[sp["fresh"][1]]
    d = lambda p, t: ((p - t) ** 2).sum(1)
    row["matcher"] = float((d(P[0], a0) + d(P[1], b0) < d(P[0], b0) + d(P[1], a0)).mean())
    row["rec_val_mean"] = (row["rec_val_role1"] + row["rec_val_role2"]) / 2
    return row


def pos_control(feat, shufl, n, seed, dev="cuda"):
    """MLP classifier: slot-ordered absolute coordinates of both boxes -> is slot 1 the figure.  Returns fresh accuracy."""
    nf, nv, nr = n
    X = torch.as_tensor(feat, dtype=torch.float32, device=dev); y = torch.as_tensor(shufl, dtype=torch.float32, device=dev)
    best = (-1, None)
    for wd in (1e-4, 1e-2):
        torch.manual_seed(77 + seed)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 128), torch.nn.ReLU(), torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1)).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=wd)
        bad, loc, pf = 0, -1, None
        for ep in range(300):
            perm = torch.randperm(nf, device=dev)
            for i in range(0, nf, 128):
                j = perm[i:i + 128]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X[j])[:, 0], y[j])
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                av = ((net(X[nf:nf + nv])[:, 0] > 0).float() == y[nf:nf + nv]).float().mean().item()
            if av > loc + 1e-4:
                loc, bad = av, 0
                with torch.no_grad():
                    pf = ((net(X[nf + nv:])[:, 0] > 0).float() == y[nf + nv:]).float().mean().item()
            else:
                bad += 1
                if bad >= 20:
                    break
        if loc > best[0]:
            best = (loc, pf)
    return dict(val_acc=best[0], fresh_acc=best[1])


def caption_judgment(name, ims_fresh, fresh_pairs, labels, names, dev):
    from transformers import AutoProcessor, CLIPModel, SiglipModel
    kind, repo = E17.MODELS[CAP_MODEL[name]]
    proc = AutoProcessor.from_pretrained(repo)
    mod = (CLIPModel if kind == "clip" else SiglipModel).from_pretrained(repo, torch_dtype=torch.float32).to(dev).eval()
    keep = [i for i, (x, y) in enumerate(fresh_pairs) if names[labels[x]] and names[labels[y]] and names[labels[x]] != names[labels[y]]]
    X = [names[labels[fresh_pairs[i][0]]] for i in keep]; Y = [names[labels[fresh_pairs[i][1]]] for i in keep]

    @torch.no_grad()
    def temb(caps):
        kw = dict(padding="max_length", max_length=64) if kind == "siglip" else dict(padding=True)
        out = []
        for s in range(0, len(caps), 256):
            t = proc.tokenizer(caps[s:s + 256], return_tensors="pt", truncation=True, **kw).to(dev)
            out.append(torch.nn.functional.normalize(mod.get_text_features(**t), dim=-1))
        return torch.cat(out)

    @torch.no_grad()
    def iemb(ims):
        out = []
        for s in range(0, len(ims), 64):
            p = proc.image_processor(ims[s:s + 64], return_tensors="pt").to(dev)
            out.append(torch.nn.functional.normalize(mod.get_image_features(**p), dim=-1))
        return torch.cat(out)
    I = iemb([ims_fresh[i] for i in keep])
    sc = lambda caps: (I * temb(caps)).sum(-1).cpu().numpy()
    g = sc([f"a photo of a {x} in front of a {y}" for x, y in zip(X, Y)])
    s = sc([f"a photo of a {y} in front of a {x}" for x, y in zip(X, Y)])
    # order-balanced variant: half of the captions name the occluded photograph first with "behind"
    odd = np.arange(len(keep)) % 2 == 1
    g2 = sc([f"a photo of a {y} behind a {x}" if o else f"a photo of a {x} in front of a {y}" for x, y, o in zip(X, Y, odd)])
    s2 = sc([f"a photo of a {x} behind a {y}" if o else f"a photo of a {y} in front of a {x}" for x, y, o in zip(X, Y, odd)])
    del mod
    torch.cuda.empty_cache()
    return dict(n=len(keep), caption_in_front=float((g > s).mean()), caption_balanced=float((g2 > s2).mean()))


def run(name, seed, images, labels, names, outdir):
    fn = os.path.join(outdir, f"{name}_s{seed}.json")
    if os.path.exists(fn):
        return
    sc = 0.1 if SMOKE else 1.0
    dev = "cuda"
    rng, splits = E30.get_split(seed, labels)
    used = splits["fit"] + splits["val"] + splits["fresh"]
    pil = {i: Image.open(io.BytesIO(images[i])).convert("RGB") for i in used}
    idx = {x: j for j, x in enumerate(used)}
    pca = list(range(len(splits["fit"])))

    def sample(ns, k):  # identical draws to E34.run_system
        prs = [(x, y) for x in ns for y in ns if x != y]
        return [prs[i] for i in rng.choice(len(prs), min(int(k), len(prs)), replace=False)]
    pairs = {"fit": sample(splits["fit"], 3000 * sc), "val": sample(splits["val"], 600 * sc), "fresh": sample(splits["fresh"], 1000 * sc)}
    n = tuple(len(pairs[k]) for k in ("fit", "val", "fresh"))
    allp = pairs["fit"] + pairs["val"] + pairs["fresh"]
    shuf = np.random.default_rng(9100 + seed).random(len(allp)) < 0.5
    lay, fr, meta = {}, {}, dict(overlap_range=[OV_LO, OV_HI], canvas=CANVAS, photo=PH, n=list(n))
    for cn, ov, s0 in (("occ", True, 9000), ("sep", False, 9500)):
        lay[cn], fr[cn] = draw_layouts(np.random.default_rng(s0 + seed), len(allp), ov)
        c = lay[cn]
        meta[f"{cn}_mean_overlap"] = float(fr[cn].mean())
        meta[f"{cn}_frac_fig_left"] = float((c[:, 0, 0] < c[:, 1, 0]).mean())
        meta[f"{cn}_frac_fig_above"] = float((c[:, 0, 1] < c[:, 1, 1]).mean())
    ims = {cn: [make_canvas(pil[x], pil[y], lay[cn][i, 0], lay[cn][i, 1]) for i, (x, y) in enumerate(allp)] for cn in lay}
    m = V.load(name, dev)
    codes = {"center": V.embed(m, [V.canvas([(pil[i], 112, (56, 56))]) for i in used], dev),
             "full": V.embed(m, [pil[i].resize((224, 224), Image.BICUBIC) for i in used], dev)}
    Ts = {cn: {l: E30.make_T(P, pca) for l, P in cd.items()} for cn, cd in codes.items()}
    sp = {k: [[idx[p[r]] for p in pairs[k]] for r in (0, 1)] for k in ("fit", "val", "fresh")}
    ia = [idx[x] for x, _ in allp]; ib = [idx[y] for _, y in allp]
    Ls = sorted({k for k in codes["center"] if k[0] == "L" and k[1:].isdigit()}, key=lambda s: int(s[1:]))
    refs = {}

    def get_ref(layer, code, probe):
        key = (layer, code, probe)
        if key not in refs:
            P = codes[code][layer]; T = Ts[code][layer]; out = {}
            for s_ in ("ref_concat", "ref_sum"):
                X = np.c_[P[ia], P[ib]] if s_ == "ref_concat" else P[ia] + P[ib]
                if probe == "linear":
                    r_ = lin_full(X, n, T, sp); out[s_] = (r_["rec_fresh_role1"] + r_["rec_fresh_role2"]) / 2
                else:
                    out[s_] = E42.mean_rec(E42.mlp_score(X, n, T, sp, seed))
            refs[key] = out
        return refs[key]

    rows = []

    def record(cname, rd, layer, code, X, probe):
        T = Ts[code][layer]
        row = lin_full(X, n, T, sp) if probe == "linear" else E42.mlp_score(X, n, T, sp, seed)
        R = E42.mean_rec(row); rf = get_ref(layer, code, probe)
        rec = dict(model=name, seed=seed, cond=cname, readout=rd, layer=layer, code=code, probe=probe, dim=int(X.shape[1]), r2=R,
                   ref_concat=rf["ref_concat"], ref_sum=rf["ref_sum"], kappa=(R - rf["ref_sum"]) / (rf["ref_concat"] - rf["ref_sum"]),
                   role_acc=(row["role_fresh_role1"] + row["role_fresh_role2"]) / 2, matcher=row.get("matcher"))
        rows.append(rec)
        print(name, seed, cname, rd, layer, code, probe, "kappa", round(rec["kappa"], 3), "role", round(rec["role_acc"], 3), "matcher", rec["matcher"], flush=True)
        return rec

    for cname in ("occ", "sep"):
        bx = boxes_of(lay[cname])
        feats = E42.extract(m, ims[cname], bx, shuf, dev, size=CANVAS)
        best = None
        for layer in Ls:
            for code in ("center", "full"):
                v = lin_full(feats[("OBJr", layer)], n, Ts[code][layer], sp)["rec_val_mean"]
                if best is None or v > best[0]:
                    best = (v, layer, code)
        _, layer, code = best
        X = feats[("OBJr", layer)]
        for probe in ("linear", "mlp"):
            record(cname, "OBJr", layer, code, X, probe)
        # constructed control: part code + fixed random projection of absolute box coordinates (E42 ctl_absx)
        T = Ts[code][layer]; fa, fb = T[ia], T[ib]
        pa = lay[cname]

        def qx(x):
            ks = np.arange(1, 5)[None]
            return np.c_[(x - .5) * np.sqrt(12), np.cos(2 * np.pi * ks * x[:, None]), np.sin(2 * np.pi * ks * x[:, None])]
        qf = np.c_[qx((pa[:, 0, 0] + PH / 2) / CANVAS), qx((pa[:, 0, 1] + PH / 2) / CANVAS)]
        qg = np.c_[qx((pa[:, 1, 0] + PH / 2) / CANVAS), qx((pa[:, 1, 1] + PH / 2) / CANVAS)]
        Wq = np.random.default_rng(56000 + seed).standard_normal((qf.shape[1], T.shape[1])) / np.sqrt(qf.shape[1])
        sw = shuf[:, None]
        X2 = np.where(sw, np.c_[fb + qg @ Wq, fa + qf @ Wq], np.c_[fa + qf @ Wq, fb + qg @ Wq])
        for probe in ("linear", "mlp"):
            record(cname, "ctl_absx", layer, code, X2, probe)
        # position-only control: slot-ordered absolute coordinates -> is slot 1 the figure
        cf = pa[:, 0, :] / CANVAS; cg = pa[:, 1, :] / CANVAS
        F = np.where(sw, np.c_[cg, cf], np.c_[cf, cg])
        pc = pos_control(F, shuf.astype(np.float32), n, seed)
        rows.append(dict(model=name, seed=seed, cond=cname, readout="pos_only_mlp", probe="mlp", role_acc=pc["fresh_acc"], val_acc=pc["val_acc"]))
        print(name, seed, cname, "pos_only_mlp", pc, flush=True)
        if cname == "occ":
            meta["selected_layer_occ"] = layer
            feats_occ = None
        del feats
    cap = None
    if name in CAP_MODEL:
        del m
        torch.cuda.empty_cache()
        fr_i = len(pairs["fit"]) + len(pairs["val"])
        cap = caption_judgment(name, ims["occ"][fr_i:], pairs["fresh"], labels, names, dev)
        print(name, seed, "caption", cap, flush=True)
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, meta=meta, caption=cap), f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--seeds", default="0+1+2")
    ap.add_argument("--outdir", default="/coc/flash10/ksingara3/compositionality-theory/experiments/results/e45")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    SMOKE = a.smoke; E34.SMOKE = a.smoke
    E.ALPHAS = np.logspace(-3, 9, 25)
    os.makedirs(a.outdir, exist_ok=True)
    images, labels = V.load_images()
    names = E17.class_names()
    for seed in map(int, a.seeds.split("+")):
        run(a.system, seed, images, labels, names, a.outdir)
