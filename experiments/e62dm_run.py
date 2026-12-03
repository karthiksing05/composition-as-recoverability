"""E62dm (R13 Phase B-DM): one-object edit on SD 1.5 / SDXL / PixArt-Sigma / Lumina-Image-2.0.
Conditions per pair and phrasing: orig, meaning (C written into A's token positions of the text-encoder output states),
pos (C written into the first-mentioned noun's positions; identical to meaning in the canonical phrasing, so that image is reused).
Generates, scores with GroundingDINO (E31 scoring: queries A, B, C separately), writes results/e62dm/<model>.json + contact sheet.
usage: e62dm_run.py --model sd15|sdxl|pixart|lumina [--npairs 50] [--tag smoke]"""
import argparse, json, os, re, sys, time
import numpy as np, torch
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e31_common import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--npairs", type=int, default=50)
ap.add_argument("--tag", default="")
ap.add_argument("--bs", type=int, default=4)
a = ap.parse_args()
dev = "cuda"
OUT = f"{ROOT}/experiments/results/e62dm"
IMG = f"{ROOT}/results/e62dm_images/{a.model}{a.tag}"
os.makedirs(OUT, exist_ok=True); os.makedirs(IMG, exist_ok=True)
SZ = 512 if a.model == "sd15" else 1024
kw = dict(local_files_only=True)

# ---------------------------------------------------------------- model + encoder wrappers
if a.model == "sd15":
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
    P = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16, safety_checker=None, **kw).to(dev)
    P.scheduler = DPMSolverMultistepScheduler.from_config(P.scheduler.config)
    gen_kw = dict(num_inference_steps=30, guidance_scale=7.5, height=SZ, width=SZ)
    wrap = lambda s: s
elif a.model == "sdxl":
    from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
    P = StableDiffusionXLPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16, **kw).to(dev)
    P.scheduler = DPMSolverMultistepScheduler.from_config(P.scheduler.config)
    gen_kw = dict(num_inference_steps=30, guidance_scale=7.5, height=SZ, width=SZ)
    wrap = lambda s: s
elif a.model == "pixart":
    from diffusers import PixArtSigmaPipeline
    P = PixArtSigmaPipeline.from_pretrained("PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", torch_dtype=torch.float16, **kw).to(dev)
    gen_kw = dict(num_inference_steps=20, guidance_scale=4.5, height=SZ, width=SZ, negative_prompt=None)
    wrap = lambda s: s.lower().strip()
elif a.model == "sana":
    import inspect
    from diffusers import SanaPipeline
    P = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_1600M_1024px_diffusers", torch_dtype=torch.bfloat16, **kw).to(dev)
    P.vae.to(torch.bfloat16)
    gen_kw = dict(num_inference_steps=20, guidance_scale=4.5, height=SZ, width=SZ, negative_prompt=None)
    CHI = list(inspect.signature(P.__call__).parameters["complex_human_instruction"].default)
    CHI_S = "\n".join(CHI)
    NCHI = len(P.tokenizer.encode(CHI_S))
    wrap = lambda s: CHI_S + s.lower().strip()
else:
    from diffusers import Lumina2Pipeline
    P = Lumina2Pipeline.from_pretrained("Alpha-VLLM/Lumina-Image-2.0", torch_dtype=torch.bfloat16, **kw).to(dev)
    gen_kw = dict(num_inference_steps=30, guidance_scale=4.0, cfg_trunc_ratio=1.0, cfg_normalization=True, height=SZ, width=SZ)
    wrap = lambda s: P.system_prompt + " <Prompt Start> " + s
P.set_progress_bar_config(disable=True)
tok = P.tokenizer


def positions(text, span):
    """token indices (in the string the pipeline tokenizes) overlapping the char span of `text` (text is already wrapped)."""
    # slow tokenizers (CLIP) have no offsets: count tokens of the prefix before / through the span (word boundaries, exact for BPE/SentencePiece here)
    full = tok(text, add_special_tokens=False)["input_ids"]
    withsp = tok(text)["input_ids"]
    lead = next(i for i in range(len(withsp)) if withsp[i:i + len(full)] == full)
    p0 = tok(text[:span[0]].rstrip(), add_special_tokens=False)["input_ids"]
    p1 = tok(text[:span[1]], add_special_tokens=False)["input_ids"]
    assert full[:len(p1)] == p1 and p1[:len(p0)] == p0, (text, span)
    return list(range(lead + len(p0), lead + len(p1)))


def build(tmpl, x, y):
    """caption and char spans of {x}, {y}"""
    out, spans, i = "", {}, 0
    for m in re.finditer(r"\{x\}|\{y\}", tmpl):
        out += tmpl[i:m.start()]
        w = x if m.group() == "{x}" else y
        spans[m.group()[1]] = (len(out), len(out) + len(w)); out += w; i = m.end()
    return out + tmpl[i:], spans


def slot_pos(tmpl, x, y, slot):
    cap, sp = build(tmpl, x, y)
    w = wrap(cap)
    off = w.index(cap)
    q = positions(w, (sp[slot][0] + off, sp[slot][1] + off))
    if a.model == "sana":  # encode_prompt keeps output index [0] + last 299 of (NCHI+298) positions: q -> q - NCHI + 2
        q = [i - NCHI + 2 for i in q]
        assert min(q) >= 1
    return q


@torch.no_grad()
def encode(prompts):
    """-> dict(pe, neg, and model-specific extras), embeddings the denoiser reads"""
    if a.model == "sd15":
        pe, npe = P.encode_prompt(prompts, dev, 1, True)
        return dict(prompt_embeds=pe, negative_prompt_embeds=npe)
    if a.model == "sdxl":
        pe, npe, ppe, nppe = P.encode_prompt(prompts, device=dev, num_images_per_prompt=1, do_classifier_free_guidance=True)
        return dict(prompt_embeds=pe, negative_prompt_embeds=npe, pooled_prompt_embeds=ppe, negative_pooled_prompt_embeds=nppe)
    if a.model == "pixart":
        pe, pm, npe, npm = P.encode_prompt(prompts, do_classifier_free_guidance=True, num_images_per_prompt=1, device=dev, clean_caption=False, max_sequence_length=300)
        return dict(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=npe, negative_prompt_attention_mask=npm)
    if a.model == "sana":
        pe, pm, npe, npm = P.encode_prompt(prompts, do_classifier_free_guidance=True, num_images_per_prompt=1, device=dev, clean_caption=False, max_sequence_length=300, complex_human_instruction=CHI)
        return dict(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=npe, negative_prompt_attention_mask=npm)
    pe, pm, npe, npm = P.encode_prompt(prompts, do_classifier_free_guidance=True, device=dev, max_sequence_length=256)
    return dict(prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=npe, negative_prompt_attention_mask=npm)


# ---------------------------------------------------------------- pairs, C choice
im = imageable()
new = im["new"]
RELT = RELS["left"]
canon_t, conv_t = RELT[0], RELT[1]
draw = sample_pairs(new, 150, 100 + list(RELS).index("left"))  # E31's draw for rel=left, mode=pairs
items_pairs, skipped = [], []
for (A, B) in draw:
    if len(items_pairs) >= a.npairs:
        break
    rng = np.random.default_rng(7000 + len(items_pairs) + 131 * len(skipped))
    nA = len(slot_pos(canon_t, A, B, "x"))
    assert nA == len(slot_pos(conv_t, A, B, "x"))
    nB = len(slot_pos(conv_t, A, B, "y"))
    cands = [c for c in new if c not in (A, B)]
    rng.shuffle(cands)
    okA = [c for c in cands if len(slot_pos(canon_t, c, B, "x")) == nA and len(slot_pos(conv_t, c, B, "x")) == nA]
    both = [c for c in okA if len(slot_pos(conv_t, A, c, "y")) == nB]
    if not okA:
        skipped.append(dict(A=A, B=B, nA=nA)); continue
    C = (both or okA)[0]
    items_pairs.append(dict(pair=len(items_pairs), A=A, B=B, C=C, nA=nA, nB=nB, posC_matches_B=bool(both)))
print(a.model, "pairs", len(items_pairs), "skipped", len(skipped), flush=True)

# jobs: one per image
jobs = []
for p in items_pairs:
    A, B, C = p["A"], p["B"], p["C"]
    seed = 12345 + p["pair"]
    cap_c, _ = build(canon_t, A, B); cap_v, _ = build(conv_t, A, B)
    # orig
    jobs.append(dict(p, phr="canon", cond="orig", cap=cap_c, seed=seed, patch=None))
    jobs.append(dict(p, phr="conv", cond="orig", cap=cap_v, seed=seed, patch=None))
    # meaning edit: A's slot (x) in both phrasings
    jobs.append(dict(p, phr="canon", cond="meaning", cap=cap_c, seed=seed, patch=dict(tmpl=canon_t, x=C, y=B, slot="x", donor=build(canon_t, C, B)[0], src=(A, B))))
    jobs.append(dict(p, phr="conv", cond="meaning", cap=cap_v, seed=seed, patch=dict(tmpl=conv_t, x=C, y=B, slot="x", donor=build(conv_t, C, B)[0], src=(A, B))))
    # positional edit: first-mentioned noun; canon = A's slot (same patch as meaning, image reused); conv = B's slot
    jobs.append(dict(p, phr="conv", cond="pos", cap=cap_v, seed=seed, patch=dict(tmpl=conv_t, x=A, y=C, slot="y", donor=build(conv_t, A, C)[0], src=(A, B))))
for j in jobs:
    j["file"] = f"p{j['pair']:03d}_{j['phr']}_{j['cond']}"


def make_embeds(batch):
    caps = [j["cap"] for j in batch]
    E = encode(caps)
    pe = E["prompt_embeds"].clone()
    npos = []
    for i, j in enumerate(batch):
        pt = j["patch"]
        if pt is None:
            npos.append(0); continue
        A, B = pt["src"]
        src_pos = slot_pos(pt["tmpl"], A, B, pt["slot"])
        don_pos = slot_pos(pt["tmpl"], pt["x"], pt["y"], pt["slot"])
        k = min(len(src_pos), len(don_pos))
        j["n_src_pos"], j["n_don_pos"] = len(src_pos), len(don_pos)
        D = encode([pt["donor"]])["prompt_embeds"]
        pe[i, src_pos[:k]] = D[0, don_pos[:k]]
        npos.append(k)
    E["prompt_embeds"] = pe
    return E


os.makedirs(f"{IMG}", exist_ok=True)
t0 = time.time()
todo = [j for j in jobs]
for b in range(0, len(todo), a.bs):
    batch = todo[b:b + a.bs]
    E = make_embeds(batch)
    gens = [torch.Generator(dev).manual_seed(j["seed"]) for j in batch]
    ex = {}
    if a.model in ("sd15", "sdxl"):
        dt = torch.float16
        ex["latents"] = torch.cat([torch.randn((1, 4, SZ // 8, SZ // 8), generator=g, device=dev, dtype=dt) for g in gens])
    else:
        ex["generator"] = gens
    out = P(**E, **ex, **gen_kw).images
    for j, img in zip(batch, out):
        j["_img"] = img.resize((384, 384), Image.LANCZOS)
        j["_img"].convert("RGB").save(f"{IMG}/{j['file']}.jpg", quality=92)
    print(b + len(batch), "/", len(todo), f"{time.time()-t0:.0f}s", flush=True)

# ---------------------------------------------------------------- GroundingDINO scoring (E31 scoring, queries per noun)
del P; torch.cuda.empty_cache()
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base", **kw)
mod = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base", **kw).to(dev).eval()


@torch.no_grad()
def detect(imgs, words):
    inp = proc(images=imgs, text=[f"{w}." for w in words], return_tensors="pt", padding=True).to(dev)
    o = mod(**inp)
    sc = o.logits.sigmoid()
    res = []
    for i, w in enumerate(words):
        ids = inp["input_ids"][i]
        keep = [t for t in range(len(ids)) if inp["attention_mask"][i, t] and t > 0 and t < int(inp["attention_mask"][i].sum()) - 2]
        s = sc[i][:, keep].max(-1).values
        k = int(s.argmax())
        res.append(dict(score=float(s[k]), box=[float(v) for v in o.pred_boxes[i, k]]))
    return res


for b in range(0, len(jobs), 8):
    batch = jobs[b:b + 8]
    imgs, words, owner = [], [], []
    for ri, j in enumerate(batch):
        for role in ("A", "B", "C"):
            imgs.append(j["_img"].convert("RGB")); words.append(j[role]); owner.append((ri, role))
    out = detect(imgs, words)
    for (ri, role), d in zip(owner, out):
        batch[ri].setdefault("det", {})[role] = d

# contact sheet: 4 pairs x (canon orig, canon meaning, conv orig, conv meaning)
cell = 192
sheet = Image.new("RGB", (4 * cell, 4 * cell + 0), "white")
byk = {(j["pair"], j["phr"], j["cond"]): j for j in jobs}
for r in range(min(4, len(items_pairs))):
    for c, key in enumerate([("canon", "orig"), ("canon", "meaning"), ("conv", "orig"), ("conv", "meaning")]):
        j = byk[(r, *key)]
        t = j["_img"].convert("RGB").resize((cell, cell))
        d = ImageDraw.Draw(t); d.rectangle([0, 0, cell, 12], fill="white")
        d.text((2, 0), f"{key[0]} {key[1]} {j['A']}>{j['C']}|{j['B']}"[:38], fill="black")
        sheet.paste(t, (c * cell, r * cell))
sheet.save(f"{OUT}/{a.model}{a.tag}_contact.png")
for j in jobs:
    j.pop("_img", None)
json.dump(dict(model=a.model, pairs=items_pairs, skipped=skipped, n_drawn=len(items_pairs) + len(skipped), jobs=jobs, thr=0.35, iou=0.6,
               pooled_note=("original pooled embedding kept" if a.model == "sdxl" else None)),
          open(f"{OUT}/{a.model}{a.tag}.json", "w", encoding="utf-8"), indent=1)
print("done", a.model, f"{time.time()-t0:.0f}s", flush=True)
