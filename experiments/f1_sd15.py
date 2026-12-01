"""F1 (PLAN_R9): SD 1.5 at seed 0 on the four pre-stated 'left' pairs, both phrasings, scored as in E31.
Generation = e31_diffusion_generate.py (DPM-Solver, 30 steps, guidance 7.5, 512 px, init noise from seed+12345, 384 px PNG);
detection = e31_score.py (GroundingDINO base, one query per noun); placement rule = e31_analyze.py (score >= 0.35 for both nouns,
IoU < 0.6, figure = first noun of the canonical sentence; correct = figure's box centre is left of the ground's).
Every listed pair is reported whatever the outcome.  Writes results/f1/f1_sd15.json and results/f1/sd15/*.png."""
import json, os
import numpy as np, torch
from PIL import Image
from e31_common import RELS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "f1")
os.makedirs(f"{OUT}/sd15", exist_ok=True)
PAIRS = [("car", "bus"), ("lamp", "sofa"), ("clock", "mirror"), ("book", "plate")]
canon, conv, axis = RELS["left"]
recs = []
for pi, (x, y) in enumerate(PAIRS):
    for phr, t in (("canon", canon), ("conv", conv)):
        recs.append(dict(file=f"p{pi}_{phr}", pair=pi, x=x, y=y, phr=phr, seed=0, caption=t.format(x=x, y=y)))

from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16, safety_checker=None).to("cuda")
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe.set_progress_bar_config(disable=True)
lat = torch.cat([torch.randn((1, 4, 64, 64), generator=torch.Generator("cuda").manual_seed(r["seed"] + 12345), device="cuda", dtype=torch.float16) for r in recs])
z = pipe(prompt=[r["caption"] for r in recs], latents=lat, num_inference_steps=30, guidance_scale=7.5, height=512, width=512, output_type="latent").images
with torch.no_grad():
    zz = z.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor
    img = pipe.vae.decode(zz).sample
    img = ((img.float() / 2 + 0.5).clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
for r, a in zip(recs, img):
    Image.fromarray(a).resize((384, 384), Image.LANCZOS).save(f"{OUT}/sd15/{r['file']}.png", compress_level=6)
del pipe; torch.cuda.empty_cache()

from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base")
mod = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base").to("cuda").eval()


@torch.no_grad()
def detect(imgs, words):
    inp = proc(images=imgs, text=[f"{w}." for w in words], return_tensors="pt", padding=True).to("cuda")
    o = mod(**inp)
    sc = o.logits.sigmoid()
    res = []
    for i, w in enumerate(words):
        ids = inp["input_ids"][i]
        keep = [j for j in range(len(ids)) if inp["attention_mask"][i, j] and j > 0 and j < int(inp["attention_mask"][i].sum()) - 2]
        s = sc[i][:, keep].max(-1).values
        k = int(s.argmax())
        res.append(dict(score=float(s[k]), box=[float(v) for v in o.pred_boxes[i, k]]))
    return res


def iou(b, c):
    def xy(b): return b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    p, q = xy(b), xy(c)
    iw, ih = max(0, min(p[2], q[2]) - max(p[0], q[0])), max(0, min(p[3], q[3]) - max(p[1], q[1]))
    i = iw * ih
    return i / (b[2] * b[3] + c[2] * c[3] - i + 1e-9)


THR, IOU = 0.35, 0.6
for b in range(0, len(recs), 2):
    batch = recs[b:b + 2]
    imgs, words, owner = [], [], []
    for ri, r in enumerate(batch):
        im = Image.open(f"{OUT}/sd15/{r['file']}.png").convert("RGB")
        for w in (r["x"], r["y"]):
            imgs.append(im); words.append(w); owner.append(ri)
    for ri, w, d in zip(owner, words, detect(imgs, words)):
        batch[ri].setdefault("det", {})[w] = d
for r in recs:
    dx, dy = r["det"][r["x"]], r["det"][r["y"]]
    r["both"] = bool(dx["score"] >= THR and dy["score"] >= THR and iou(dx["box"], dy["box"]) < IOU)
    r["xfirst"] = bool(dx["box"][0] < dy["box"][0])  # figure box centre left of the ground's
    r["correct"] = bool(r["both"] and r["xfirst"])
summ = []
for pi, (x, y) in enumerate(PAIRS):
    c, v = recs[2 * pi], recs[2 * pi + 1]
    summ.append(dict(pair=[x, y], canon_both=c["both"], canon_correct=c["correct"], conv_both=v["both"], conv_correct=v["correct"],
                     both_phrasings_correct=bool(c["correct"] and v["correct"])))
n = sum(s["both_phrasings_correct"] for s in summ)
json.dump(dict(thr=THR, iou=IOU, seed=0, records=recs, summary=summ, n_correct_both_phrasings=n, n_pairs=len(PAIRS)),
          open(f"{OUT}/f1_sd15.json", "w", encoding="utf-8"), indent=1)
for r in recs:
    print(r["caption"], "| both", r["both"], "figure-left", r["xfirst"], "| scores", {k: round(v["score"], 3) for k, v in r["det"].items()})
print("pairs correct in both phrasings:", n, "of", len(PAIRS))
