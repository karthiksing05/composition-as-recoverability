"""E63 (R13, exploratory): MEANING+LATER, ALL-TOKENS (and SDXL later+pooled) edits on the E62dm pairs. See notes/audit/PLAN_R13.md E63."""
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
OUT = f"{ROOT}/experiments/results/e63"
IMG = f"{ROOT}/results/e63_images/{a.model}"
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


# ---------------------------------------------------------------- pairs: exactly E62dm's (read from its json), new conditions
J62 = json.load(open(f"{ROOT}/experiments/results/e62dm/{a.model}.json", encoding="utf-8"))
items_pairs, skipped = J62["pairs"][:a.npairs], J62["skipped"]
RELT = RELS["left"]
canon_t, conv_t = RELT[0], RELT[1]
print(a.model, "pairs", len(items_pairs), flush=True)
CONDS = ["later", "all"] + (["later_pool"] if a.model == "sdxl" else [])
jobs = []
for p in items_pairs:
    A, B, C = p["A"], p["B"], p["C"]
    seed = 12345 + p["pair"]
    for phr, tmpl in (("canon", canon_t), ("conv", conv_t)):
        cap = build(tmpl, A, B)[0]
        for cond in CONDS:
            jobs.append(dict(p, phr=phr, cond=cond, cap=cap, seed=seed,
                             patch=dict(tmpl=tmpl, x=C, y=B, slot="x", donor=build(tmpl, C, B)[0], src=(A, B))))
for j in jobs:
    j["file"] = f"p{j['pair']:03d}_{j['phr']}_{j['cond']}"


def make_embeds(batch):
    E = encode([j["cap"] for j in batch])
    pe = E["prompt_embeds"].clone()
    pool = E["pooled_prompt_embeds"].clone() if "pooled_prompt_embeds" in E else None
    for i, j in enumerate(batch):
        pt = j["patch"]
        A, B = pt["src"]
        src_pos = slot_pos(pt["tmpl"], A, B, pt["slot"])
        don_pos = slot_pos(pt["tmpl"], pt["x"], pt["y"], pt["slot"])
        assert src_pos == don_pos, (src_pos, don_pos)  # C has A's token count, so the donor aligns position by position
        Dd = encode([pt["donor"]])
        D = Dd["prompt_embeds"]
        assert D.shape == pe[i:i + 1].shape
        if j["cond"] == "all":
            pe[i] = D[0]
        else:  # later / later_pool: the figure noun's tokens and every later position (incl. EOS and padding)
            s0 = min(src_pos)
            pe[i, s0:] = D[0, s0:]
        if j["cond"] == "later_pool":
            pool[i] = Dd["pooled_prompt_embeds"][0]
        if j["cond"] == "all" and pool is not None:
            pool[i] = Dd["pooled_prompt_embeds"][0]  # SDXL ALL-TOKENS: the whole donor prompt incl. pooled
    E["prompt_embeds"] = pe
    if pool is not None:
        E["pooled_prompt_embeds"] = pool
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


# contact sheet: 4 pairs, canonical phrasing: unedited, meaning (E62dm images), later, all; row labels in-image
IM62 = f"{ROOT}/results/e62dm_images/{a.model}"
cell = 192
sheet = Image.new("RGB", (4 * cell, 4 * cell), "white")
byk = {(j["pair"], j["phr"], j["cond"]): j for j in jobs}
for r in range(min(4, len(items_pairs))):
    for c, cond in enumerate(["orig", "meaning", "later", "all"]):
        if cond in ("orig", "meaning"):
            t = Image.open(f"{IM62}/p{r:03d}_canon_{cond}.jpg").convert("RGB").resize((cell, cell)); p = items_pairs[r]
        else:
            j = byk[(r, "canon", cond)]; t = j["_img"].convert("RGB").resize((cell, cell)); p = j
        d = ImageDraw.Draw(t); d.rectangle([0, 0, cell, 12], fill="white")
        d.text((2, 0), f"canon {cond} {p['A']}>{p['C']}|{p['B']}"[:38], fill="black")
        sheet.paste(t, (c * cell, r * cell))
sheet.save(f"{OUT}/{a.model}_contact.png")
for j in jobs:
    j.pop("_img", None)
json.dump(dict(model=a.model, pairs=items_pairs, jobs=jobs, thr=0.35, iou=0.6,
               pooled_note=("later: original pooled kept; later_pool and all: donor pooled" if a.model == "sdxl" else None)),
          open(f"{OUT}/{a.model}.json", "w", encoding="utf-8"), indent=1)
print("done", a.model, f"{time.time()-t0:.0f}s", flush=True)
