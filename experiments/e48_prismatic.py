"""E48: matched-recipe VLMs (Prismatic, TRI-ML/prismatic-vlms) that differ only in the vision backbone.  Design: notes/audit/PLAN_R10.md section E48.

Per backbone and seed:
  kappa     of the backbone's patch states (box features pooled in each photograph's box, random slot order = E34/E45's OBJr),
            linear probe, E34/E45 part codes, splits, references, validation-chosen (layer, code), on
              fixed  E8's BESIDE canvas (224, read at the backbone's native size, E34 "fixed")
              moved  E34's random-position canvas (448, read at 448 with interpolated position embeddings, E34 "rand")
              occ    E45's occlusion canvas (448, same reading)
            secondary: the moved and occlusion canvases read at the backbone's native size (what the VLM's backbone sees).
  VLM role accuracy of the full Prismatic VLM on the same canvases of the fresh pairs: forced choice between the two class
            names ("Which object is on the left / in front, the X or the Y?"), score = summed log-probability of the name
            tokens as the assistant's answer, both option orders; accuracy = mean over pairs and both orders.
            The VLM reads each canvas at its own resolution (224 / 384) through its own image transform.
  k-NN      (k = 20, cosine, DINO-style temperature-weighted vote, T = 0.07) accuracy of the backbone's pooled embedding,
            Tiny-ImageNet train as the bank, validation as queries (a property of the backbone: computed once).
Backbone weights are the TIMM weights Prismatic freezes (verified against the loaded VLM's featurizer in the smoke run).
"""
import argparse, io, json, os, sys, time
import numpy as np
import torch
from PIL import Image
import e4_pretrained as E
import e8_vision as V
import e30_diffusion_photos as E30
import e34_relative_places as E34
import e45_occlusion as E45
import e17_encoder_behavior as E17

CANVAS, PH = E34.CANVAS, E34.PH
SMOKE = False
BACKBONES = {  # system: (prismatic model id, [timm names], native size, vision_backbone_id)
    "clip-224px": ("clip-224px+7b", ["vit_large_patch14_clip_224.openai"], 224),
    "siglip-224px": ("siglip-224px+7b", ["vit_so400m_patch14_siglip_224"], 224),
    "dinov2-224px": ("dinov2-224px+7b", ["vit_large_patch14_reg4_dinov2.lvd142m"], 224),
    "in1k-224px": ("in1k-224px+7b", ["vit_large_patch16_224.augreg_in21k_ft_in1k"], 224),
    "dinosiglip-384px": ("dinosiglip-384px-resize-naive+7b", ["vit_large_patch14_reg4_dinov2.lvd142m", "vit_so400m_patch14_siglip_384"], 384),
}
NAMES = None


# ---------------------------------------------------------------- backbone states
class Backbone:
    """One or two TIMM ViTs (fused = channel concatenation of the patch states at matching depth fractions)."""
    def __init__(self, system, dev="cuda"):
        import timm
        _, tn, self.size0 = BACKBONES[system]
        self.dev = dev
        self.nets, self.mean, self.std, self.prefix, self.depth = [], [], [], [], []
        for n in tn:
            m = timm.create_model(n, pretrained=True, num_classes=0, img_size=self.size0, dynamic_img_size=True).to(dev).eval()
            cfg = timm.data.resolve_model_data_config(m)
            self.nets.append(m); self.mean.append(np.array(cfg["mean"], np.float32)); self.std.append(np.array(cfg["std"], np.float32))
            self.prefix.append(m.num_prefix_tokens); self.depth.append(len(m.blocks))
        self.cap = [dict() for _ in self.nets]
        for k, m in enumerate(self.nets):
            for i, b in enumerate(m.blocks):
                b.register_forward_hook(lambda mod, inp, out, k=k, i=i: self.cap[k].__setitem__(i + 1, out))

    def qlayers(self, k):
        L = self.depth[k]
        return [L // 4, L // 2, (3 * L) // 4, L]

    def prep(self, ims, size, k):
        x = np.stack([(np.asarray(im.resize((size, size), Image.BICUBIC), np.float32) / 255 - self.mean[k]) / self.std[k] for im in ims])
        ps = self.nets[k].patch_embed.patch_size[0]
        c = (size // ps) * ps  # 384 is not a multiple of 14: the patch conv (as in Prismatic's timm 0.9) drops the last 6 px on the right/bottom
        return torch.from_numpy(x[:, :c, :c]).permute(0, 3, 1, 2).to(self.dev)

    @torch.no_grad()
    def run(self, ims, size, boxes=None, shuf=None, bs=32, want="obj"):
        """want 'obj': {q1..q4: (N, 2*C) OBJr box features}; 'mean': {q1..q4: (N, C) token mean}; both q-keyed by depth fraction."""
        out = {}
        for s in range(0, len(ims), bs):
            parts = {}
            for k, m in enumerate(self.nets):
                m(self.prep(ims[s:s + bs], size, k))
                for qi, li in enumerate(self.qlayers(k)):
                    h = self.cap[k][li].float()
                    if want == "mean":
                        parts.setdefault(f"q{qi + 1}", []).append(h.mean(1))
                    else:
                        p = h[:, self.prefix[k]:]
                        g = int(round(p.shape[1] ** 0.5))
                        f = p.reshape(len(p), g, g, -1).permute(0, 3, 1, 2)
                        parts.setdefault(f"q{qi + 1}", []).append(f)
            for q, fs in parts.items():
                if want == "mean":
                    out.setdefault(q, []).append(torch.cat(fs, 1).cpu())
                else:
                    f = torch.cat(fs, 1)
                    d = E34.readouts(f, boxes[s:s + bs], shuf[s:s + bs], ())
                    out.setdefault(q, []).append(d["OBJr"].cpu())
        return {q: torch.cat(v) for q, v in out.items()}

    @torch.no_grad()
    def pooled(self, ims, bs=128):
        out = []
        for s in range(0, len(ims), bs):
            e = [torch.nn.functional.normalize(m(self.prep(ims[s:s + bs], self.size0, k)).float(), dim=-1) for k, m in enumerate(self.nets)]
            out.append(torch.cat(e, 1))
        return torch.cat(out)


# ---------------------------------------------------------------- k-NN benchmark covariate
def knn_benchmark(bb, outdir, system, k=20, T=0.07):
    fn = os.path.join(outdir, f"{system}_knn.json")
    if os.path.exists(fn):
        return json.load(open(fn))
    import glob, pandas as pd
    root = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--zh-plus--tiny-imagenet/snapshots/*/data/"))[0]
    tr = pd.read_parquet(glob.glob(root + "train-*.parquet")[0]); va = pd.read_parquet(glob.glob(root + "valid-*.parquet")[0])
    if SMOKE:
        tr = tr.iloc[::20]; va = va.iloc[::20]
    dec = lambda df: [Image.open(io.BytesIO(d["bytes"])).convert("RGB") for d in df["image"]]
    Ftr = bb.pooled(dec(tr)); Fva = bb.pooled(dec(va))
    ytr = torch.as_tensor(tr["label"].to_numpy()).to(bb.dev); yva = torch.as_tensor(va["label"].to_numpy()).to(bb.dev)
    correct = 0
    for s in range(0, len(Fva), 500):
        sim = Fva[s:s + 500] @ Ftr.T
        v, i = sim.topk(k, dim=1)
        w = torch.exp(v / T)
        votes = torch.zeros(len(v), 200, device=bb.dev).scatter_add_(1, ytr[i], w)
        correct += int((votes.argmax(1) == yva[s:s + 500]).sum())
    res = dict(system=system, knn20_acc=correct / len(Fva), n_bank=len(Ftr), n_query=len(Fva), k=k, T=T, dim=int(Ftr.shape[1]))
    json.dump(res, open(fn, "w"), indent=1)
    return res


# ---------------------------------------------------------------- stimuli (E34 / E45 draws, unchanged)
def build(seed, images, labels):
    sc = 0.1 if SMOKE else 1.0
    rng, splits = E30.get_split(seed, labels)
    used = splits["fit"] + splits["val"] + splits["fresh"]
    pil = {i: Image.open(io.BytesIO(images[i])).convert("RGB") for i in used}
    idx = {x: j for j, x in enumerate(used)}

    def sample(ns, k):  # identical draws to E34.run_system / E45.run
        prs = [(x, y) for x in ns for y in ns if x != y]
        return [prs[i] for i in rng.choice(len(prs), min(int(k), len(prs)), replace=False)]
    pairs = {"fit": sample(splits["fit"], 3000 * sc), "val": sample(splits["val"], 600 * sc), "fresh": sample(splits["fresh"], 1000 * sc)}
    n = tuple(len(pairs[k]) for k in ("fit", "val", "fresh"))
    allp = pairs["fit"] + pairs["val"] + pairs["fresh"]
    # E34 moved ("rand") layouts and slot shuffles
    r2g = np.random.default_rng(7000 + seed)
    pl = [E34.place(r2g) for _ in allp]
    shuf34 = r2g.random(len(allp)) < 0.5
    # E45 occlusion layouts and slot shuffles
    shuf45 = np.random.default_rng(9100 + seed).random(len(allp)) < 0.5
    lay, _ = E45.draw_layouts(np.random.default_rng(9000 + seed), len(allp), True)
    C = {
        "fixed": dict(ims=[V.compose("beside", pil[x], pil[y]) for x, y in allp], boxes=[E34.FIXED_BOX] * len(allp), shuf=shuf34, size=None),
        "moved": dict(ims=[E34.rand_canvas(pil[x], pil[y], *p) for (x, y), p in zip(allp, pl)], boxes=[E34.rand_box(*p) for p in pl], shuf=shuf34, size=CANVAS),
        "occ": dict(ims=[E45.make_canvas(pil[x], pil[y], lay[i, 0], lay[i, 1]) for i, (x, y) in enumerate(allp)], boxes=E45.boxes_of(lay), shuf=shuf45, size=CANVAS),
    }
    return dict(labels=labels, pil=pil, idx=idx, splits=splits, pairs=pairs, n=n, allp=allp, C=C, used=used, pca=list(range(len(splits["fit"]))))


def kappa_run(bb, system, seed, S, outdir):
    fn = os.path.join(outdir, f"{system}_s{seed}_kappa.json")
    if os.path.exists(fn):
        return
    pil, idx, n, allp, pairs, used = S["pil"], S["idx"], S["n"], S["allp"], S["pairs"], S["used"]
    codes = {"center": bb.run([V.canvas([(pil[i], 112, (56, 56))]) for i in used], bb.size0, want="mean"),
             "full": bb.run([pil[i].resize((224, 224), Image.BICUBIC) for i in used], bb.size0, want="mean")}
    codes = {c: {q: v.numpy() for q, v in d.items()} for c, d in codes.items()}
    Ts = {c: {q: E30.make_T(P, S["pca"]) for q, P in d.items()} for c, d in codes.items()}
    sp = {k: [[idx[p[r]] for p in pairs[k]] for r in (0, 1)] for k in ("fit", "val", "fresh")}
    ia = [idx[x] for x, _ in allp]; ib = [idx[y] for _, y in allp]
    refs = {}

    def get_ref(q, code):
        if (q, code) not in refs:
            P = codes[code][q]; T = Ts[code][q]; o = {}
            for s_ in ("ref_concat", "ref_sum"):
                X = np.c_[P[ia], P[ib]] if s_ == "ref_concat" else P[ia] + P[ib]
                r_ = E45.lin_full(X, n, T, sp); o[s_] = (r_["rec_fresh_role1"] + r_["rec_fresh_role2"]) / 2
            refs[(q, code)] = o
        return refs[(q, code)]
    rows = []
    for cname, c in S["C"].items():
        for read, size in (("primary", c["size"] or bb.size0), ("native", bb.size0)):
            if read == "native" and cname == "fixed":
                continue
            feats = bb.run(c["ims"], size, c["boxes"], c["shuf"])
            best, cand = None, {}
            for q, X in feats.items():
                for code in ("center", "full"):
                    r = E45.lin_full(X, n, Ts[code][q], sp)
                    rf = get_ref(q, code)
                    R = (r["rec_fresh_role1"] + r["rec_fresh_role2"]) / 2
                    cand[(q, code)] = dict(val=r["rec_val_mean"], r2=R, kappa=(R - rf["ref_sum"]) / (rf["ref_concat"] - rf["ref_sum"]),
                                           ref_concat=rf["ref_concat"], ref_sum=rf["ref_sum"],
                                           role_acc=(r["role_fresh_role1"] + r["role_fresh_role2"]) / 2, matcher=r["matcher"], dim=int(X.shape[1]))
                    if best is None or r["rec_val_mean"] > best[0]:
                        best = (r["rec_val_mean"], q, code)
            _, q, code = best
            rows.append(dict(system=system, seed=seed, cond=cname, read=read, size=size, layer=q, code=code, **{k: v for k, v in cand[(q, code)].items()},
                             all_cells={f"{a}|{b}": dict(val=v["val"], kappa=v["kappa"]) for (a, b), v in cand.items()}))
            print(system, seed, cname, read, size, q, code, "kappa", round(rows[-1]["kappa"], 3), "role(probe)", round(rows[-1]["role_acc"], 3), flush=True)
            del feats
    meta = dict(n=list(n), qlayers=[bb.qlayers(k) for k in range(len(bb.nets))], native=bb.size0)
    json.dump(dict(rows=rows, meta=meta), open(fn, "w"), indent=1)


# ---------------------------------------------------------------- the VLM
QUESTION = {"fixed": "left", "moved": "left", "occ": "in front"}


def load_vlm(system, dev):
    from prismatic.models.load import load
    vlm = load(BACKBONES[system][0])
    # Prismatic was written for timm 0.9.10, where get_intermediate_layers returns a tuple; this env has timm 1.x (returns a list).
    # Re-create the same forward: patch tokens of the SECOND-TO-LAST block (n = {L-2}), no norm, no prefix tokens.
    fe = vlm.vision_backbone
    for f in ([fe.dino_featurizer, fe.siglip_featurizer] if hasattr(fe, "dino_featurizer") else [fe.featurizer]):
        ps = f.patch_embed.patch_size[0]
        f.patch_embed.strict_img_size = False  # (378 = 27 x 14 gives the pretrained 27 x 27 grid, so no pos-embed resampling) same as the kappa stage (378 = 27 patches = the pretrained grid)
        f.forward = (lambda g, i, ps: (lambda x: g(x[..., :(x.shape[-2] // ps) * ps, :(x.shape[-1] // ps) * ps], n=[i])[0]))(f.get_intermediate_layers, len(f.blocks) - 2, ps)  # crop as in kappa stage
    vlm.to(dev, dtype=torch.bfloat16).eval()
    return vlm


@torch.no_grad()
def vlm_scores(vlm, ims, prompts, answers, dev, bs=16):
    """Summed log-probability of each answer string given (image, prompt)."""
    tok = vlm.llm_backbone.tokenizer
    tf = vlm.vision_backbone.image_transform
    out = []
    for s in range(0, len(ims), bs):
        pv = [tf(im) for im in ims[s:s + bs]]
        pv = {k: torch.stack([p[k] for p in pv]).to(dev, torch.bfloat16) for k in pv[0]} if isinstance(pv[0], dict) else torch.stack(pv).to(dev, torch.bfloat16)
        pre, full = [], []
        for p, a in zip(prompts[s:s + bs], answers[s:s + bs]):
            pb = vlm.get_prompt_builder(); pb.add_turn("human", p)
            t = pb.get_prompt()
            pre.append(tok(t, truncation=True).input_ids); full.append(tok(t + " " + a, truncation=True).input_ids)
        Lm = max(len(f) for f in full)
        ids = torch.full((len(full), Lm), tok.pad_token_id, dtype=torch.long); am = torch.zeros((len(full), Lm), dtype=torch.long)
        for i, f in enumerate(full):
            assert f[:len(pre[i])] == pre[i], "answer tokenization not a continuation of the prompt"
            ids[i, :len(f)] = torch.tensor(f); am[i, :len(f)] = 1
        o = vlm(input_ids=ids.to(dev), attention_mask=am.to(dev), pixel_values=pv)
        lg = o.logits.float()
        off = lg.shape[1] - Lm
        lp = torch.log_softmax(lg, -1)
        for i, f in enumerate(full):
            tot = 0.0
            for j in range(len(pre[i]), len(f)):
                tot += float(lp[i, off + j - 1, f[j]])
            out.append(tot)
        del o, lg, lp
    return np.array(out)


def vlm_run(vlm, system, seed, S, outdir, dev="cuda"):
    fn = os.path.join(outdir, f"{system}_s{seed}_vlm.json")
    if os.path.exists(fn):
        return
    ns = len(S["pairs"]["fit"]) + len(S["pairs"]["val"])
    fresh = S["pairs"]["fresh"]
    labels = S["labels"]
    keep = [i for i, (x, y) in enumerate(fresh) if NAMES[labels[x]] and NAMES[labels[y]] and NAMES[labels[x]] != NAMES[labels[y]]]
    if SMOKE:
        keep = keep[:30]
    X = [NAMES[labels[fresh[i][0]]] for i in keep]; Y = [NAMES[labels[fresh[i][1]]] for i in keep]  # X = figure (left / occluder)
    res = dict(system=system, seed=seed, n_pairs=len(keep), acc={}, acc_by_order={})
    for cname, c in S["C"].items():
        ims = [c["ims"][ns + i] for i in keep]
        rel = QUESTION[cname]
        sc = {}
        for order in (0, 1):  # order 0: figure named first in the question; order 1: ground first
            A = X if order == 0 else Y; B = Y if order == 0 else X
            prompts = [f"Which object is {rel}, the {a} or the {b}? Answer with the name only." for a, b in zip(A, B)]
            lf = vlm_scores(vlm, ims, prompts, X, dev); lg = vlm_scores(vlm, ims, prompts, Y, dev)
            sc[order] = (lf > lg)
        res["acc_by_order"][cname] = [float(sc[0].mean()), float(sc[1].mean())]
        res["acc"][cname] = float((sc[0].mean() + sc[1].mean()) / 2)
        print(system, seed, "vlm", cname, res["acc_by_order"][cname], flush=True)
    json.dump(res, open(fn, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--seeds", default="0+1+2")
    ap.add_argument("--outdir", default="/coc/flash10/ksingara3/compositionality-theory/experiments/results/e48")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stages", default="kappa+knn+vlm")
    a = ap.parse_args()
    SMOKE = a.smoke; E34.SMOKE = a.smoke
    E.ALPHAS = np.logspace(-3, 9, 25)
    os.makedirs(a.outdir, exist_ok=True)
    seeds = list(map(int, a.seeds.split("+")))
    images, labels = V.load_images()
    NAMES = E17.class_names()
    stages = a.stages.split("+")
    if "kappa" in stages or "knn" in stages:
        bb = Backbone(a.system)
        if "knn" in stages:
            print(knn_benchmark(bb, a.outdir, a.system), flush=True)
        if "kappa" in stages:
            for seed in seeds:
                if not os.path.exists(os.path.join(a.outdir, f"{a.system}_s{seed}_kappa.json")):
                    kappa_run(bb, a.system, seed, build(seed, images, labels), a.outdir)
        del bb
        torch.cuda.empty_cache()
    if "vlm" in stages:
        vlm = load_vlm(a.system, "cuda")
        if SMOKE:  # the frozen featurizer in the VLM is the TIMM pretrained backbone
            import timm
            fe = vlm.vision_backbone
            fs = [fe.dino_featurizer, fe.siglip_featurizer] if hasattr(fe, "dino_featurizer") else [fe.featurizer]
            for f, n in zip(fs, BACKBONES[a.system][1]):
                ref = timm.create_model(n, pretrained=True, num_classes=0, img_size=BACKBONES[a.system][2])
                sd = f.state_dict(); rd = ref.state_dict()
                diff = max(float((sd[k].float().cpu() - rd[k].float()).abs().max()) for k in rd if k in sd and sd[k].is_floating_point())
                print("featurizer weight max abs diff vs timm", n, diff, flush=True)
        for seed in seeds:
            if not os.path.exists(os.path.join(a.outdir, f"{a.system}_s{seed}_vlm.json")):
                vlm_run(vlm, a.system, seed, build(seed, images, labels), a.outdir)
