"""E50: attribute binding at random positions in rendered scenes.  Design: notes/audit/PLAN_R10.md section E50.

Scenes: 448 x 448 canvas, two filled silhouettes from a 24-shape set (procedural masks), independent random positions and
sizes (box side in {48, 64, 80, 96}), boxes disjoint.  One object is red, one blue; role = colour (role 1 = red, role 2 = blue).
Per seed the 24 shapes are split 12 fit / 4 val / 8 fresh (the 8 held-out shapes never enter the probe or the PCA).
A part = (shape, size) instance; its code = the encoder's token-mean state of that silhouette (neutral grey) alone, drawn at
the scale it has in the scene on a 224 canvas ("center") or filling it ("full"); whitened PCA-16 over the fit instances (E30.make_T).
Readout (E34 OBJr / E42.extract / E45): token states pooled in each object's full box, random slot order; linear probe =
E34.probe (E4 ridge, penalty on validation); layer and code chosen on validation scenes.  kappa = (R2 - R2_sum) / (R2_concat - R2_sum),
references on the same part codes.  Shuffled-role floor: the role labels of fit and val scenes are swapped at random within each
whole (5 shuffles), the probe is fitted on those labels and scored against the true roles on fresh scenes.
Position control (E45.pos_control): MLP on slot-ordered box coordinates and sides predicting which slot holds the red object.
Behavior (Qwen2.5-VL-7B-Instruct, LLaVA-OneVision-7B): "What shape is the red/blue object?" forced choice A/B between the two
shapes present, both option orders, letter logits; naming of each shape alone (24-way lettered choice) is scored first.
"""
import argparse, copy, json, math, os, types
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
import e4_pretrained as E
import e8_vision as V
import e30_diffusion_photos as E30
import e34_relative_places as E34
import e42_moved_controls as E42
import e45_occlusion as E45

CANVAS = 448
SIDES = (48, 64, 80, 96)
RED, BLUE, GREY = (220, 30, 30), (30, 60, 220), (70, 70, 70)
BG = V.BG
SMOKE = False
FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "FiraSans-Bold.ttf")
HF = {"siglip2-so400m": "google/siglip2-so400m-patch14-384", "qwen25vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
      "llava-ov-7b": "llava-hf/llava-onevision-qwen2-7b-ov-hf"}
VLMS = ("qwen25vl-7b", "llava-ov-7b")


# ---------------------------------------------------------------- shapes
def _reg(n, r=.46, a0=-90):
    return [(.5 + r * math.cos(math.radians(a0 + 360 * i / n)), .5 + r * math.sin(math.radians(a0 + 360 * i / n))) for i in range(n)]


def _star(n, ro, ri):
    return [(.5 + (ro if i % 2 == 0 else ri) * math.cos(math.radians(-90 + 180 * i / n)),
             .5 + (ro if i % 2 == 0 else ri) * math.sin(math.radians(-90 + 180 * i / n))) for i in range(2 * n)]


def _heart():
    t = np.linspace(0, 2 * np.pi, 120)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return [(.5 + .028 * a, .45 - .028 * b) for a, b in zip(x, y)]


POLY = {
    "triangle": _reg(3, .52), "diamond": _reg(4), "pentagon": _reg(5), "hexagon": _reg(6), "octagon": _reg(8, .47, -67.5),
    "star": _star(5, .5, .21), "four-point star": _star(4, .5, .15), "six-point star": _star(6, .5, .27),
    "trapezoid": [(.25, .22), (.75, .22), (.95, .78), (.05, .78)], "parallelogram": [(.3, .22), (.95, .22), (.7, .78), (.05, .78)],
    "arrow": [(.05, .38), (.55, .38), (.55, .12), (.95, .5), (.55, .88), (.55, .62), (.05, .62)],
    "cross": [(.35, .08), (.65, .08), (.65, .35), (.92, .35), (.92, .65), (.65, .65), (.65, .92), (.35, .92), (.35, .65), (.08, .65), (.08, .35), (.35, .35)],
    "chevron": [(.1, .15), (.45, .15), (.9, .5), (.45, .85), (.1, .85), (.55, .5)],
    "heart": _heart(),
    "semicircle": [(.5 + .46 * math.cos(math.radians(a)), .72 - .46 * math.sin(math.radians(a))) for a in np.linspace(0, 180, 60)],
}
LETTERS = {"letter T": "T", "letter L": "L", "letter H": "H", "letter Z": "Z", "letter E": "E"}
SHAPES = ["triangle", "square", "pentagon", "hexagon", "octagon", "diamond", "circle", "ellipse", "semicircle", "trapezoid", "crescent",
          "heart", "arrow", "cross", "star", "four-point star", "six-point star", "chevron", "parallelogram"] + list(LETTERS)
assert len(SHAPES) == 24 and len(set(SHAPES)) == 24
_MASKS = {}


def shape_mask(name, s):
    """filled silhouette as an 'L' mask of side s (4x supersampled)."""
    key = (name, s)
    if key in _MASKS:
        return _MASKS[key]
    S = 4 * s
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    sc = lambda pts: [(x * S, y * S) for x, y in pts]
    if name in POLY:
        d.polygon(sc(POLY[name]), fill=255)
    elif name == "square":
        d.rectangle([.12 * S, .12 * S, .88 * S, .88 * S], fill=255)
    elif name == "circle":
        d.ellipse([.05 * S, .05 * S, .95 * S, .95 * S], fill=255)
    elif name == "ellipse":
        d.ellipse([.03 * S, .26 * S, .97 * S, .74 * S], fill=255)
    elif name == "crescent":
        d.ellipse([.05 * S, .05 * S, .95 * S, .95 * S], fill=255)
        d.ellipse([.30 * S, .0 * S, 1.1 * S, .9 * S], fill=0)
    elif name in LETTERS:
        f = ImageFont.truetype(FONT, int(.95 * S))
        bb = d.textbbox((0, 0), LETTERS[name], font=f)
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        d.text(((S - w) / 2 - bb[0], (S - h) / 2 - bb[1]), LETTERS[name], font=f, fill=255)
    else:
        raise KeyError(name)
    m = im.resize((s, s), Image.LANCZOS)
    _MASKS[key] = m
    return m


def paste_obj(c, shape, side, xy, colour):
    c.paste(Image.new("RGB", (side, side), colour), (int(xy[0]), int(xy[1])), shape_mask(SHAPES[shape], side))


def part_image(shape, zi, code):
    c = Image.new("RGB", (224, 224), BG)
    side = int(round((112 * SIDES[zi] / 80) if code == "center" else (224 * SIDES[zi] / 96)))
    paste_obj(c, shape, side, ((224 - side) // 2, (224 - side) // 2), GREY)
    return c


# ---------------------------------------------------------------- scenes
def draw_scenes(rng, pool, n):
    """returns shapes (n,2) [role1 = red, role2 = blue], size idx (n,2), top-left corners (n,2,2); boxes disjoint."""
    L = len(pool)
    ia = rng.integers(0, L, n); ib = (ia + rng.integers(1, L, n)) % L
    shp = np.stack([np.asarray(pool)[ia], np.asarray(pool)[ib]], 1)
    zi = rng.integers(0, len(SIDES), (n, 2))
    side = np.asarray(SIDES)[zi]
    pos = np.zeros((n, 2, 2), int)
    todo = np.arange(n)
    while len(todo):
        sd = side[todo]
        p = np.floor(rng.random((len(todo), 2, 2)) * (CANVAS - sd[..., None] + 1)).astype(int)
        ox = np.minimum(p[:, 0, 0] + sd[:, 0], p[:, 1, 0] + sd[:, 1]) - np.maximum(p[:, 0, 0], p[:, 1, 0])
        oy = np.minimum(p[:, 0, 1] + sd[:, 0], p[:, 1, 1] + sd[:, 1]) - np.maximum(p[:, 0, 1], p[:, 1, 1])
        ok = (ox <= 0) | (oy <= 0)
        pos[todo[ok]] = p[ok]
        todo = todo[~ok]
    return shp, zi, pos


def render_scene(shp, zi, pos):
    c = Image.new("RGB", (CANVAS, CANVAS), BG)
    for k, col in enumerate((RED, BLUE)):
        paste_obj(c, int(shp[k]), SIDES[int(zi[k])], pos[k], col)
    return c


def boxes_of(zi, pos):
    s = np.asarray(SIDES)[zi]
    return np.stack([np.concatenate([pos[:, k] / CANVAS, (pos[:, k] + s[:, k:k + 1]) / CANVAS], 1) for k in (0, 1)], 1)  # (n, 2, 4)


# ---------------------------------------------------------------- encoders (HF vision towers behind E42.extract's call interface)
class Qwen25Tower:
    """Qwen2.5-VL vision tower (float32 copy).  pixel_values (B,3,H,W) normalised -> hidden_states list of (B, h*w, D) patch states
    (window order undone, 2x2 merge blocks flattened back to the raster); hs[0] = patch embeddings, hs[i] = output of block i-1."""
    def __init__(self, visual):
        self.v = visual.eval()

    @torch.no_grad()
    def __call__(self, pixel_values, output_hidden_states=True, **kw):
        B, _, H, W = pixel_values.shape
        gh, gw = H // 14, W // 14
        hs = None
        for s in range(0, B, 4):
            x = pixel_values[s:s + 4]; b = len(x)
            xx = x[:, None].repeat(1, 2, 1, 1, 1).reshape(b, 2, 3, gh // 2, 2, 14, gw // 2, 2, 14)
            xx = xx.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(b * gh * gw, 3 * 2 * 14 * 14)
            grid = torch.tensor([[1, gh, gw]] * b, device=x.device)
            cap = []
            hooks = [self.v.patch_embed.register_forward_hook(lambda m, i, o: cap.append((o, False)))]
            hooks += [blk.register_forward_hook(lambda m, i, o: cap.append((o, True))) for blk in self.v.blocks]
            self.v(xx, grid_thw=grid)
            for h in hooks:
                h.remove()
            wi, _ = self.v.get_window_index(grid)
            rev = torch.argsort(wi)
            outs = []
            for o, perm in cap:
                D = o.shape[-1]
                if perm:
                    o = o.reshape(-1, 4, D)[rev].reshape(-1, D)
                o = o.reshape(b, gh // 2, gw // 2, 2, 2, D).permute(0, 1, 3, 2, 4, 5).reshape(b, gh * gw, D)
                outs.append(o)
            hs = outs if hs is None else [torch.cat([a, c]) for a, c in zip(hs, outs)]
        return types.SimpleNamespace(hidden_states=tuple(hs))


class Siglip2Tower:
    def __init__(self, vm):
        self.vm = vm.eval()

    @torch.no_grad()
    def __call__(self, pixel_values, output_hidden_states=True, **kw):
        B, C, H, W = pixel_values.shape
        gh, gw = H // 14, W // 14
        x = pixel_values.reshape(B, C, gh, 14, gw, 14).permute(0, 2, 4, 3, 5, 1).reshape(B, gh * gw, 14 * 14 * C)
        ss = torch.tensor([[gh, gw]] * B, device=x.device)
        o = self.vm.vision_model(pixel_values=x, attention_mask=torch.ones(B, gh * gw, dtype=torch.long, device=x.device),
                                 spatial_shapes=ss, output_hidden_states=True)
        return types.SimpleNamespace(hidden_states=o.hidden_states)


def mean_std(proc, default=(0.5, 0.5, 0.5)):
    ip = getattr(proc, "image_processor", proc)
    return np.array(ip.image_mean if ip.image_mean else default, np.float32), np.array(ip.image_std if ip.image_std else default, np.float32)


def load_encoder(name, dev):
    """returns (m, vlm) with m = (tower, native size, mean, std, kind) as in e8_vision.load; vlm = (model, processor) or None."""
    from transformers import AutoImageProcessor, AutoProcessor
    if name in ("dinov2-l", "clip-h14-img", "rand-clip-b32-img"):
        return V.load(name, dev), None
    if name == "siglip2-so400m":  # the fixed-resolution 384 checkpoint is a SigLIP-architecture tower
        from transformers import SiglipVisionModel
        mod = SiglipVisionModel.from_pretrained(HF[name], torch_dtype=torch.float32).to(dev).eval()
        mean, std = mean_std(AutoImageProcessor.from_pretrained(HF[name]))
        return (mod, 384, mean, std, "siglip"), None
    if name == "qwen25vl-7b":
        from transformers import Qwen2_5_VLForConditionalGeneration
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(HF[name], torch_dtype=torch.bfloat16).to(dev).eval()
        proc = AutoProcessor.from_pretrained(HF[name])
        proc.tokenizer.padding_side = "left"
        mean, std = mean_std(proc)
        vis = copy.deepcopy(model.model.visual).float()
        return (Qwen25Tower(vis), 224, mean, std, "siglip"), (model, proc)
    if name == "llava-ov-7b":
        from transformers import LlavaOnevisionForConditionalGeneration
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(HF[name], torch_dtype=torch.bfloat16).to(dev).eval()
        proc = AutoProcessor.from_pretrained(HF[name])
        proc.tokenizer.padding_side = "left"
        mean, std = mean_std(proc)
        tower = copy.deepcopy(model.model.vision_tower).float().eval()
        return (tower, 384, mean, std, "siglip"), (model, proc)
    raise KeyError(name)


@torch.no_grad()
def embed(m, ims, dev, bs=32):
    """token-mean state at layers L//4, L//2, 3L//4, L of images resized to the tower's native size (as e8_vision.embed)."""
    mod, size, mean, std, kind = m
    out = {}
    for s in range(0, len(ims), bs):
        x = np.stack([(np.asarray(im.resize((size, size), Image.BICUBIC), np.float32) / 255 - mean) / std for im in ims[s:s + bs]])
        hs = mod(pixel_values=torch.from_numpy(x).permute(0, 3, 1, 2).to(dev), output_hidden_states=True).hidden_states
        L = len(hs) - 1
        for li in sorted({L // 4, L // 2, (3 * L) // 4, L}):
            out.setdefault(f"L{li}", []).append(hs[li].mean(1).float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


# ---------------------------------------------------------------- behavior
def letter_ids(tok, n):
    ids = []
    for i in range(n):
        t = tok.encode(chr(65 + i), add_special_tokens=False)
        assert len(t) == 1, (chr(65 + i), t)
        ids.append(t[0])
    return ids


@torch.no_grad()
def ask(model, proc, imgs, questions, nopt, dev, bs=4):
    """letter logits over the first nopt letters at the answer position, one row per (image, question)."""
    ids = letter_ids(proc.tokenizer, nopt)
    out = []
    for s in range(0, len(imgs), bs):
        texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}],
                                          add_generation_prompt=True, tokenize=False) for q in questions[s:s + bs]]
        inp = proc(text=texts, images=imgs[s:s + bs], padding=True, return_tensors="pt").to(dev, torch.bfloat16)
        lg = model(**inp, logits_to_keep=1).logits[:, -1].float()
        out.append(lg[:, ids].cpu().numpy())
    return np.concatenate(out)


def naming(model, proc, dev, seed):
    """each shape alone (3 renders: red 80 px, blue 64 px, red 96 px at random positions), 24-way lettered forced choice."""
    rng = np.random.default_rng(31000 + seed)
    imgs, qs, gold = [], [], []
    for sh in range(24):
        for zi, col in ((2, RED), (1, BLUE), (3, RED)):
            side = SIDES[zi]
            c = Image.new("RGB", (CANVAS, CANVAS), BG)
            paste_obj(c, sh, side, rng.integers(0, CANVAS - side + 1, 2), col)
            order = rng.permutation(24)
            q = "What shape is the object in the image?\n" + "\n".join(f"{chr(65 + i)}. {SHAPES[o]}" for i, o in enumerate(order)) + \
                "\nAnswer with the option's letter from the given choices directly."
            imgs.append(c); qs.append(q); gold.append(int(np.where(order == sh)[0][0]))
    lg = ask(model, proc, imgs, qs, 24, dev)
    ok = (lg.argmax(1) == np.asarray(gold)).reshape(24, 3)
    return dict(acc=float(ok.mean()), per_shape={SHAPES[i]: float(ok[i].mean()) for i in range(24)},
                namable=[SHAPES[i] for i in range(24) if ok[i].mean() >= 2 / 3 - 1e-9])


def behavior(model, proc, dev, ims, shp, n_scenes, names_ok):
    """red / blue question x both option orders on the first n_scenes fresh scenes."""
    imgs, qs, gold, meta = [], [], [], []
    for i in range(n_scenes):
        for role, colour in ((0, "red"), (1, "blue")):
            for order in (0, 1):  # order 0: asked shape is option A
                a, b = int(shp[i, role]), int(shp[i, 1 - role])
                opts = (a, b) if order == 0 else (b, a)
                qs.append(f"What shape is the {colour} object?\nA. {SHAPES[opts[0]]}\nB. {SHAPES[opts[1]]}\nAnswer with the option's letter from the given choices directly.")
                imgs.append(ims[i]); gold.append(order); meta.append((i, role, order))
    lg = ask(model, proc, imgs, qs, 2, dev)
    pred = lg.argmax(1); gold = np.asarray(gold); meta = np.asarray(meta)
    ok = pred == gold
    both = np.array([SHAPES[int(shp[i, 0])] in names_ok and SHAPES[int(shp[i, 1])] in names_ok for i in meta[:, 0]])
    return dict(n_queries=int(len(ok)), acc=float(ok.mean()), acc_red=float(ok[meta[:, 1] == 0].mean()), acc_blue=float(ok[meta[:, 1] == 1].mean()),
                acc_order_A=float(ok[meta[:, 2] == 0].mean()), acc_order_B=float(ok[meta[:, 2] == 1].mean()), frac_pred_A=float((pred == 0).mean()),
                n_both_namable=int(both.sum()), acc_both_namable=float(ok[both].mean()) if both.any() else None,
                mean_pA_margin=float((lg[:, 0] - lg[:, 1]).mean()))


# ---------------------------------------------------------------- one (system, seed)
def run(name, seed, enc, outdir, dev="cuda"):
    fn = os.path.join(outdir, f"{name}_s{seed}.json")
    if os.path.exists(fn):
        return
    m, vlm = enc
    sc = 0.1 if SMOKE else 1.0
    rng = np.random.default_rng(7500 + seed)
    perm = rng.permutation(24)
    pools = dict(fresh=[int(v) for v in perm[:8]], val=[int(v) for v in perm[8:12]], fit=[int(v) for v in perm[12:]])
    N = dict(fit=int(3000 * sc), val=int(600 * sc), fresh=int(1000 * sc))
    n = (N["fit"], N["val"], N["fresh"])
    S = {k: draw_scenes(rng, pools[k], N[k]) for k in ("fit", "val", "fresh")}
    shp = np.concatenate([S[k][0] for k in ("fit", "val", "fresh")]); zi = np.concatenate([S[k][1] for k in ("fit", "val", "fresh")])
    pos = np.concatenate([S[k][2] for k in ("fit", "val", "fresh")])
    nall = len(shp)
    shuf = rng.random(nall) < 0.5
    ims = [render_scene(shp[i], zi[i], pos[i]) for i in range(nall)]
    bx = boxes_of(zi, pos)
    inst = shp * len(SIDES) + zi  # part-instance id of role-1 / role-2 object
    ia, ib = inst[:, 0], inst[:, 1]
    off = np.cumsum([0, N["fit"], N["val"]])
    sp = {k: [inst[off[j]:off[j] + N[k], r] for r in (0, 1)] for j, k in enumerate(("fit", "val", "fresh"))}
    pca = [s * len(SIDES) + z for s in pools["fit"] for z in range(len(SIDES))]
    codes = {c: embed(m, [part_image(s, z, c) for s in range(24) for z in range(len(SIDES))], dev) for c in ("center", "full")}
    Ts = {c: {l: E30.make_T(P, pca) for l, P in cd.items()} for c, cd in codes.items()}
    Ls = sorted(codes["center"], key=lambda s: int(s[1:]))
    feats = E42.extract(m, ims, bx, shuf, dev, size=CANVAS)
    refs = {}

    def get_ref(layer, code):
        if (layer, code) not in refs:
            P = codes[code][layer]; T = Ts[code][layer]; o = {}
            for s_ in ("ref_concat", "ref_sum"):
                X = np.c_[P[ia], P[ib]] if s_ == "ref_concat" else P[ia] + P[ib]
                r_ = E45.lin_full(X, n, T, sp); o[s_] = (r_["rec_fresh_role1"] + r_["rec_fresh_role2"]) / 2
            refs[(layer, code)] = o
        return refs[(layer, code)]
    sel = []
    best = None
    for layer in Ls:
        for code in ("center", "full"):
            v = E45.lin_full(feats[("OBJr", layer)], n, Ts[code][layer], sp)["rec_val_mean"]
            sel.append(dict(layer=layer, code=code, rec_val_mean=v))
            if best is None or v > best[0]:
                best = (v, layer, code)
    _, layer, code = best
    X = feats[("OBJr", layer)]; T = Ts[code][layer]
    rf = get_ref(layer, code)
    kap = lambda R: (R - rf["ref_sum"]) / (rf["ref_concat"] - rf["ref_sum"])
    row = E45.lin_full(X, n, T, sp)
    R = (row["rec_fresh_role1"] + row["rec_fresh_role2"]) / 2
    res = dict(model=name, seed=seed, layer=layer, code=code, dim=int(X.shape[1]), r2=R, ref_concat=rf["ref_concat"], ref_sum=rf["ref_sum"],
               kappa=kap(R), role_acc=(row["role_fresh_role1"] + row["role_fresh_role2"]) / 2, matcher=row["matcher"], selection=sel)
    print(name, seed, "layer", layer, code, "kappa", round(res["kappa"], 3), "role", round(res["role_acc"], 3), flush=True)
    # shuffled-role floor: swap the role labels of fit and val scenes at random within each whole
    fk, fr = [], []
    for j in range(5):
        r2g = np.random.default_rng(88000 + 10 * seed + j)
        sps = {"fresh": sp["fresh"]}
        for k in ("fit", "val"):
            sw = r2g.random(N[k]) < 0.5
            sps[k] = [np.where(sw, sp[k][1], sp[k][0]), np.where(sw, sp[k][0], sp[k][1])]
        rw = E45.lin_full(X, n, T, sps)
        fk.append(kap((rw["rec_fresh_role1"] + rw["rec_fresh_role2"]) / 2)); fr.append((rw["role_fresh_role1"] + rw["role_fresh_role2"]) / 2)
    res.update(floor_kappa_mean=float(np.mean(fk)), floor_kappa_max=float(np.max(fk)), floor_kappa_all=fk, floor_role_acc=float(np.mean(fr)))
    print(name, seed, "floor kappa", round(res["floor_kappa_mean"], 3), "max", round(res["floor_kappa_max"], 3), flush=True)
    # position-only control: slot-ordered box coordinates + side -> is slot 1 the red object
    side = np.asarray(SIDES)[zi]
    cf = np.c_[pos[:, 0] / CANVAS, side[:, :1] / CANVAS]; cg = np.c_[pos[:, 1] / CANVAS, side[:, 1:] / CANVAS]
    F = np.where(shuf[:, None], np.c_[cg, cf], np.c_[cf, cg])
    pc = E45.pos_control(F, shuf.astype(np.float32), n, seed)
    res.update(pos_acc=pc["fresh_acc"], pos_val_acc=pc["val_acc"])
    print(name, seed, "position-only", pc, flush=True)
    del feats
    torch.cuda.empty_cache()
    if vlm is not None:
        model, proc = vlm
        nm = naming(model, proc, dev, seed)
        nb = 10 if SMOKE else 150
        a0 = off[2]
        bh = behavior(model, proc, dev, ims[a0:], shp[a0:], nb, set(nm["namable"]))
        res["naming"] = nm; res["behavior"] = bh
        print(name, seed, "naming", round(nm["acc"], 3), "behavior", bh, flush=True)
    res["meta"] = dict(pools=pools, n=list(n), sides=list(SIDES), frac_slot_swapped=float(shuf.mean()))
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


def examples(outdir):
    d = os.path.join(outdir, "examples"); os.makedirs(d, exist_ok=True)
    sheet = Image.new("RGB", (6 * 100, 4 * 120), (255, 255, 255)); dr = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(FONT, 12)
    for i, nm in enumerate(SHAPES):
        c = Image.new("RGB", (96, 96), BG); paste_obj(c, i, 80, (8, 8), RED)
        sheet.paste(c, ((i % 6) * 100 + 2, (i // 6) * 120 + 2)); dr.text(((i % 6) * 100 + 4, (i // 6) * 120 + 100), nm, fill=(0, 0, 0), font=f)
    sheet.save(os.path.join(d, "shapes.png"))
    rng = np.random.default_rng(7500)
    perm = rng.permutation(24)
    shp, zi, pos = draw_scenes(rng, [int(v) for v in perm[12:]], 3)
    for i in range(3):
        render_scene(shp[i], zi[i], pos[i]).save(os.path.join(d, f"scene_fit_{i}.png"))
    shp, zi, pos = draw_scenes(rng, [int(v) for v in perm[:8]], 3)
    for i in range(3):
        render_scene(shp[i], zi[i], pos[i]).save(os.path.join(d, f"scene_heldout_{i}.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system")
    ap.add_argument("--seeds", default="0+1+2")
    ap.add_argument("--outdir", default="/coc/flash10/ksingara3/compositionality-theory/experiments/results/e50")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--examples", action="store_true")
    a = ap.parse_args()
    SMOKE = a.smoke; E34.SMOKE = a.smoke
    E.ALPHAS = np.logspace(-3, 9, 25)
    os.makedirs(a.outdir, exist_ok=True)
    if a.examples:
        examples(a.outdir)
    if a.system:
        enc = load_encoder(a.system, "cuda")
        for seed in map(int, a.seeds.split("+")):
            run(a.system, seed, enc, a.outdir)
