"""F1 (PLAN_R9), panels 1c and fig_intro: the Tiny-ImageNet car and bus photographs.
Classes by the dataset's own names (WordNet lemma of each wnid, as e17_encoder_behavior.class_names).  Photographs: for seed 0
(E8's split: np.random.default_rng(0), 120/30/50 classes, 5/5/6 photographs per class) the held-out photo split is the 'fresh'
split; the photograph of a class is its lowest-index member of that split.  If car or bus is not a fresh class, stop and report.
Outputs (results/f1/f1_photos.json):
  caption   SigLIP so400m image-text scores of the beside canvas (car left, bus right) against the swapped caption (E17 scoring)
  probe     E8-grid quadrant probe (G6, 'full' part code, the SigLIP setting of the paper), fitted for seed 0 as e8_grid.run
            (3000 fitting pairs, ridge penalty on 600 validation pairs); its prediction for the canvas, and the nearest of the
            300 fresh photographs (cosine, as E8's identity) for each role
  clip      CLIP-B/32: cosine of the image embedding of the canvas and of the swapped canvas (also the pooler_output cosine)"""
import io, json, os
import numpy as np, torch
from PIL import Image
import e4_pretrained as E
import e8_vision as V
import e8_grid as G
from e17_encoder_behavior import class_names, caption

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "f1")
os.makedirs(OUT, exist_ok=True)
E.ALPHAS = np.logspace(-3, 9, 25)
dev = "cuda"
images, labels = V.load_images()
names = class_names()
print("classes containing 'car' or 'bus':", [(i, n) for i, n in enumerate(names) if n and ("car" in n.split() or "bus" in n.split())], flush=True)
print("classes containing 'car'/'bus' as a substring:", [(i, n) for i, n in enumerate(names) if n and ("car" in n or "bus" in n)], flush=True)
CAR = [i for i, n in enumerate(names) if n == "sports car"]; BUS = [i for i, n in enumerate(names) if n == "school bus"]
assert len(CAR) == 1 and len(BUS) == 1
CAR, BUS = CAR[0], BUS[0]

rng = np.random.default_rng(0)
cls = rng.permutation(200)
splits, s0, split_of = {}, 0, {}
for k, n, per in zip(("fit", "val", "fresh"), V.N_CLS, V.PER_CLS):
    ids = []
    for c in cls[s0:s0 + n]:
        ids += [int(i) for i in rng.choice(np.where(labels == c)[0], per, replace=False)]
        split_of[int(c)] = k
    splits[k] = ids; s0 += n
print("split of car class:", split_of[CAR], "bus class:", split_of[BUS], flush=True)
res = dict(car_class=CAR, bus_class=BUS, car_name=names[CAR], bus_name=names[BUS], car_split=split_of[CAR], bus_split=split_of[BUS])
if split_of[CAR] != "fresh" or split_of[BUS] != "fresh":
    res["stopped"] = "car and/or bus is not in the held-out (fresh) photo split of seed 0; Fig 1c stopped per the rule (no probe, no caption judgment)"
    print(res, flush=True)
    # fig_intro only (an illustration, no held-out claim): the lowest-index photograph of each class in the whole training set
    a_idx, b_idx = int(np.where(labels == CAR)[0][0]), int(np.where(labels == BUS)[0][0])
    res["intro_photos"] = dict(rule="lowest dataset index of each class (Fig 1c split rule not satisfiable)", car_index=a_idx, bus_index=b_idx)
    pil = lambda i: Image.open(io.BytesIO(images[i])).convert("RGB")
    canv, swap = V.compose("beside", pil(a_idx), pil(b_idx)), V.compose("beside", pil(b_idx), pil(a_idx))
    from transformers import AutoProcessor, CLIPModel
    crepo = "openai/clip-vit-base-patch32"
    cp = AutoProcessor.from_pretrained(crepo); cm = CLIPModel.from_pretrained(crepo, torch_dtype=torch.float32).to(dev).eval()
    with torch.no_grad():
        px = cp.image_processor([canv, swap], return_tensors="pt").to(dev)
        e = torch.nn.functional.normalize(cm.get_image_features(**px), dim=-1)
        po = torch.nn.functional.normalize(cm.vision_model(**px).pooler_output, dim=-1)
    res["clip"] = dict(cos_image_embedding=float((e[0] * e[1]).sum()), cos_pooler_output=float((po[0] * po[1]).sum()))
    print("clip", res["clip"], flush=True)
    json.dump(res, open(f"{OUT}/f1_photos.json", "w", encoding="utf-8"), indent=1)
    raise SystemExit(0)
pick = lambda c: min(i for i in splits["fresh"] if labels[i] == c)
a_idx, b_idx = pick(CAR), pick(BUS)
res.update(car_index=a_idx, bus_index=b_idx, car_fresh_photos=sorted(i for i in splits["fresh"] if labels[i] == CAR),
           bus_fresh_photos=sorted(i for i in splits["fresh"] if labels[i] == BUS))
pil = lambda i: Image.open(io.BytesIO(images[i])).convert("RGB")
car, bus = pil(a_idx), pil(b_idx)
canv, swap = V.compose("beside", car, bus), V.compose("beside", bus, car)

# ---- caption judgment (SigLIP so400m, E17 scoring)
from transformers import AutoProcessor, SiglipModel, CLIPModel
repo = "google/siglip-so400m-patch14-384"
proc = AutoProcessor.from_pretrained(repo); sm = SiglipModel.from_pretrained(repo, torch_dtype=torch.float32).to(dev).eval()
@torch.no_grad()
def judge(model, proc, kind, im, caps):
    p = proc.image_processor([im], return_tensors="pt").to(dev)
    ie = torch.nn.functional.normalize(model.get_image_features(**p), dim=-1)
    kw = dict(padding="max_length", max_length=64) if kind == "siglip" else dict(padding=True)
    t = proc.tokenizer(caps, return_tensors="pt", truncation=True, **kw).to(dev)
    te = torch.nn.functional.normalize(model.get_text_features(**t), dim=-1)
    return (ie @ te.T)[0].cpu().numpy().tolist()
res["caption"] = {}
for tag, (x, y) in (("plain", ("car", "bus")), ("class_names", (names[CAR], names[BUS]))):
    caps = [f"a photo of a {x} on the left and a {y} on the right", f"a photo of a {y} on the left and a {x} on the right"]
    s = judge(sm, proc, "siglip", canv, caps)
    res["caption"][tag] = dict(captions=caps, scores=s, correct_caption_wins=bool(s[0] > s[1]), margin=s[0] - s[1])
    print("caption", tag, res["caption"][tag], flush=True)
del sm; torch.cuda.empty_cache()

# ---- quadrant probe (e8_grid.run, beside, G6, full code), seed 0
m = V.load("siglip-so400m", dev)
used = splits["fit"] + splits["val"] + splits["fresh"]
ipil = {i: pil(i) for i in used}
codes = V.embed(m, [ipil[i].resize((224, 224), Image.BICUBIC) for i in used], dev)["L6"]  # 'full' code
idx = {x: j for j, x in enumerate(used)}
pca = list(range(len(splits["fit"])))
pmu = codes[pca].mean(0)
_, sv, Vt = np.linalg.svd(codes[pca] - pmu, full_matrices=False)
T = (codes - pmu) @ Vt[:E.K_PCA].T / (sv[:E.K_PCA] / np.sqrt(len(pca)))
def sample(ns, k):
    prs = [(x, y) for x in ns for y in ns if x != y]
    return [prs[i] for i in rng.choice(len(prs), min(k, len(prs)), replace=False)]
allfit = sample(splits["fit"], 3800); fit_pairs = allfit[:3000]
val_pairs = sample(splits["val"], 600); fresh_pairs = sample(splits["fresh"], 1000)
ev = fresh_pairs[:300]
allp = fit_pairs + val_pairs + ev
Hg = G.embed_grid(m, [V.compose("beside", ipil[x], ipil[y]) for x, y in allp] + [canv, swap], dev)["G6"]
Hf, Hv, He, Hc, Hs = Hg[:3000], Hg[3000:3600], Hg[3600:3900], Hg[3900], Hg[3901]
mu = Hf.mean(0)
cand = splits["fresh"]; C = T[[idx[x] for x in cand]]
res["probe"] = dict(layer="G6", code="full", n_fit_pairs=3000, n_val_pairs=600)
for role in (0, 1):
    reg = E.RidgePath(Hf - mu, T[[idx[p[role]] for p in fit_pairs]]).select(Hv - mu, T[[idx[p[role]] for p in val_pairs]])
    pe = reg.predict(He - mu); tgt = T[[idx[p[role]] for p in ev]]; oth = T[[idx[p[1 - role]] for p in ev]]
    ident = float((E.cosmat(pe, C).argmax(1) == np.array([cand.index(p[role]) for p in ev])).mean())
    rolea = float((((pe - tgt) ** 2).sum(1) < ((pe - oth) ** 2).sum(1)).mean())
    out = {}
    for tag, H_, truth in (("canvas", Hc, (a_idx, b_idx)[role]), ("swapped", Hs, (b_idx, a_idx)[role])):
        p = reg.predict((H_ - mu)[None])
        j = int(E.cosmat(p, C).argmax(1)[0]); r = cand[j]
        out[tag] = dict(returned_index=r, returned_class=names[int(labels[r])], truth_index=truth, correct=bool(r == truth),
                        dist_to_car=float(np.linalg.norm(p[0] - T[idx[a_idx]])), dist_to_bus=float(np.linalg.norm(p[0] - T[idx[b_idx]])))
    res["probe"][f"role{role + 1}"] = dict(alpha=float(reg.a), heldout_ident_300=ident, heldout_role_acc_300=rolea, **out)
    print("probe role", role + 1, res["probe"][f"role{role + 1}"], flush=True)
del m; torch.cuda.empty_cache()

# ---- CLIP-B/32 pooled embedding of the canvas and its swap
crepo = "openai/clip-vit-base-patch32"
cp = AutoProcessor.from_pretrained(crepo); cm = CLIPModel.from_pretrained(crepo, torch_dtype=torch.float32).to(dev).eval()
with torch.no_grad():
    px = cp.image_processor([canv, swap], return_tensors="pt").to(dev)
    e = torch.nn.functional.normalize(cm.get_image_features(**px), dim=-1)
    po = cm.vision_model(**px).pooler_output
    po = torch.nn.functional.normalize(po, dim=-1)
res["clip"] = dict(cos_image_embedding=float((e[0] * e[1]).sum()), cos_pooler_output=float((po[0] * po[1]).sum()))
# reference: the same canvas against a different pair swap is not computed; only the registered quantity is reported
print("clip", res["clip"], flush=True)
json.dump(res, open(f"{OUT}/f1_photos.json", "w", encoding="utf-8"), indent=1)
