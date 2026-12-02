"""E57 (PLAN_R12): context-agnostic composition (CA) of the text-conditioning state of text-to-image diffusion models vs placement success.

parts:
  text   CA of the caption-encoder token states the denoiser reads (all tokens; noun tokens), per model.
  gen    E31/E35 'pairs' generation for a model not yet run (sana) -> results/e57/images/<model>, index in results/e57/index
  img    CA of denoiser image tokens at a fixed mid timestep (secondary), fixed noise latent, prompt varied.
  agg    summary: placement table (E31 numbers reused), CA table, Spearman rho, verdicts -> results/e57/summary.txt

CA definition (PLAN_R12):  state h(w) of caption w = (figure f, ground g, phrasing p in {canon, conv}); roles fixed by meaning (figure = role 1).
Swap x->x' in role r inside context c = (other part z, phrasing p):  D_r(s|c) = h(x' in r, c) - h(x in r, c).
 CI_r = 1 - E_s Var_c[D_r] / E_{s,c}||D_r - E D_r||^2 ;  RS = E||D_1 - D_2||^2 / E(||D_1||^2+||D_2||^2) (capped 1) ;  CA = mean_r CI_r * RS.
Swap nouns are drawn from the held-out ('new') imageable nouns, never touched by any fitted procedure (nothing is fitted for CA).
Contexts: K=12 shared contexts per (relation, seed) = 6 other nouns z (new pool, disjoint from swap nouns) x 2 phrasings.
Secondary (CIm): one orthogonal map + scale per context fitted on P_train swaps (validation nouns), PCA-48 of the train displacements, scored on test swaps.
Constructed calibration with the model's own part vectors u(x) = state of "a x": concat-by-meaning (CA=1), sum (CA=0), copy-by-position (converse breaks it).
State pools: 'all' = mean over the caption's tokens (system prompt excluded for Gemma-based encoders); 'noun' = mean over the tokens of both nouns.
"""
import argparse, json, os, sys, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = "/coc/flash10/ksingara3/compositionality-theory"
R31 = f"{ROOT}/results/e31"
R57 = f"{ROOT}/experiments/results/e57"
RELS = {
    "on": ("a {x} on a {y}", "a {y} under a {x}", "v"),
    "above": ("a {x} above a {y}", "a {y} below a {x}", "v"),
    "left": ("a {x} to the left of a {y}", "a {y} to the right of a {x}", "h"),
}
MODELS = ["sd15", "sdxl", "pixart", "lumina", "sana"]
HUB = "/coc/flash10/ksingara3/home_cache/huggingface"
SYS = ("You are an assistant designed to generate superior images with the superior degree of image-text alignment based on "
       "textual prompts or user prompts. <Prompt Start> ")  # Lumina-Image-2.0 pipeline system prompt (as e35_text)


def caption(tmpl_pair, f, g, p):
    canon, conv, _ = tmpl_pair
    return (canon if p == 0 else conv).format(x=f, y=g)


def spans(tmpl_pair, f, g, p):
    """caption string and char spans of figure and ground nouns."""
    t = tmpl_pair[0] if p == 0 else tmpl_pair[1]
    out, sp, pos = "", {}, 0
    for piece in re.split(r"(\{x\}|\{y\})", t):
        if piece in ("{x}", "{y}"):
            w = f if piece == "{x}" else g
            sp[piece] = (len(out), len(out) + len(w)); out += w
        else:
            out += piece
    return out, [sp["{x}"], sp.get("{y}", (0, 0))]


# ------------------------------------------------------------------ text encoders
class Enc:
    LAYERS = ("q25", "q50", "q75", "Lm1", "L", "den")

    def __init__(self, model, dev="cuda"):
        import torch
        from transformers import AutoTokenizer
        self.torch, self.dev, self.model = torch, dev, model
        kw = dict(local_files_only=True)
        self.prefix = ""
        if model in ("sd15", "sdxl"):
            from transformers import CLIPTextModel, CLIPTextModelWithProjection
            R = {"sd15": "runwayml/stable-diffusion-v1-5", "sdxl": "stabilityai/stable-diffusion-xl-base-1.0"}[model]
            self.tok = AutoTokenizer.from_pretrained(R, subfolder="tokenizer", **kw)
            self.mods = [CLIPTextModel.from_pretrained(R, subfolder="text_encoder", torch_dtype=torch.float16, **kw).to(dev).eval()]
            if model == "sdxl":
                self.mods.append(CLIPTextModelWithProjection.from_pretrained(R, subfolder="text_encoder_2", torch_dtype=torch.float16, **kw).to(dev).eval())
        elif model == "pixart":
            from transformers import T5EncoderModel
            R = "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS"
            self.tok = AutoTokenizer.from_pretrained(R, subfolder="tokenizer", **kw)
            self.mods = [T5EncoderModel.from_pretrained(R, subfolder="text_encoder", torch_dtype=torch.bfloat16, **kw).to(dev).eval()]
        elif model == "lumina":
            from transformers import AutoModel
            R = "Alpha-VLLM/Lumina-Image-2.0"
            self.tok = AutoTokenizer.from_pretrained(R, subfolder="tokenizer", **kw); self.tok.padding_side = "right"
            self.mods = [AutoModel.from_pretrained(R, subfolder="text_encoder", torch_dtype=torch.bfloat16, **kw).to(dev).eval()]
            self.prefix = SYS
            self.n0 = len(self.tok(SYS.rstrip())["input_ids"])
        elif model == "sana":
            from transformers import AutoModel
            R = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
            self.tok = AutoTokenizer.from_pretrained(R, subfolder="tokenizer", **kw); self.tok.padding_side = "right"
            self.mods = [AutoModel.from_pretrained(R, subfolder="text_encoder", torch_dtype=torch.bfloat16, **kw).to(dev).eval()]

    def _layer_ids(self, nh):
        L = nh - 1
        return dict(q25=L // 4, q50=L // 2, q75=(3 * L) // 4, Lm1=L - 1, L=L)

    def embed(self, items, tmpls, bs=96):
        """items: list of (tmpl_key_index, f, g, p) -> dict[(layer,pool)] -> (N,d) float32"""
        torch = self.torch
        out = {}
        texts, nsp = [], []
        for ti, f, g, p in items:
            t, sp = spans(tmpls[ti], f, g, p)
            texts.append(self.prefix + t); nsp.append([(a + len(self.prefix), b + len(self.prefix)) for a, b in sp])
        for s in range(0, len(texts), bs):
            tx = texts[s:s + bs]
            b = self.tok(tx, padding=True, return_tensors="pt", return_offsets_mapping=True)
            off = b.pop("offset_mapping")
            b = {k: v.to(self.dev) for k, v in b.items()}
            am = b["attention_mask"].float()
            if self.prefix:
                am[:, :self.n0] = 0
            nm = torch.zeros_like(am)
            for i, sp in enumerate(nsp[s:s + bs]):
                for (a, c) in sp:
                    ov = (off[i, :, 0] < c) & (off[i, :, 1] > a) & (off[i, :, 1] > off[i, :, 0])
                    nm[i] = torch.maximum(nm[i], ov.to(self.dev).float())
            nm = nm * (am > 0).float()
            with torch.no_grad():
                per = []
                for m in self.mods:
                    o = m(**b, output_hidden_states=True)
                    per.append(o)
                for ln in self.LAYERS:
                    hs_parts = []
                    for m, o in zip(self.mods, per):
                        hs = o.hidden_states
                        if ln == "den":
                            if self.model == "sd15":
                                h = o.last_hidden_state
                            elif self.model == "sdxl":
                                h = hs[-2]
                            elif self.model == "lumina":
                                h = hs[-2]
                            else:
                                h = hs[-1]
                        else:
                            h = hs[self._layer_ids(len(hs))[ln]]
                        hs_parts.append(h.float())
                    h = torch.cat(hs_parts, -1)
                    for pool, mk in (("all", am), ("noun", nm)):
                        v = (h * mk.unsqueeze(-1)).sum(1) / mk.sum(1, keepdim=True).clamp(min=1)
                        out.setdefault((ln, pool), []).append(v.cpu().numpy())
        return {k: np.concatenate(v) for k, v in out.items()}


# ------------------------------------------------------------------ CA metrics
def ca_from(H):
    """H: dict r1a,r1b,r2a,r2b each (S,K,d): states with swap noun a/b in role r."""
    D = [H["r1b"] - H["r1a"], H["r2b"] - H["r2a"]]
    cis = []
    for d in D:
        within = ((d - d.mean(1, keepdims=True)) ** 2).sum(-1).mean()
        total = ((d - d.mean((0, 1))) ** 2).sum(-1).mean()
        cis.append(float(1 - within / max(total, 1e-12)))
    rs = float(min(1.0, ((D[0] - D[1]) ** 2).sum(-1).mean() / max((D[0] ** 2).sum(-1).mean() + (D[1] ** 2).sum(-1).mean(), 1e-12)))
    return dict(CI1=cis[0], CI2=cis[1], CI=float(np.mean(cis)), RS=rs, CA=float(np.mean(cis)) * rs)


def ci_mapped(Htr, Hte, k=48):
    """CI after one orthogonal map + scale per context, fitted on train swaps, scored on test swaps (mean over roles)."""
    out = []
    for r in ("1", "2"):
        Dtr = Htr["r" + r + "b"] - Htr["r" + r + "a"]  # (S,K,d)
        Dte = Hte["r" + r + "b"] - Hte["r" + r + "a"]
        mu = Dtr.reshape(-1, Dtr.shape[-1]).mean(0)
        _, _, Vt = np.linalg.svd((Dtr - mu).reshape(-1, Dtr.shape[-1]), full_matrices=False)
        V = Vt[:k].T
        Ptr, Pte = (Dtr - mu) @ V, (Dte - mu) @ V
        K = Ptr.shape[1]
        ref = Ptr[:, 0]
        M = []
        for c in range(K):
            X = Ptr[:, c]
            U, S, Vh = np.linalg.svd(X.T @ ref)
            R = U @ Vh
            sc = S.sum() / max((X ** 2).sum(), 1e-12)
            M.append((R, sc))
        Q = np.stack([Pte[:, c] @ M[c][0] * M[c][1] for c in range(K)], 1)
        within = ((Q - Q.mean(1, keepdims=True)) ** 2).sum(-1).mean()
        total = ((Q - Q.mean((0, 1))) ** 2).sum(-1).mean()
        out.append(float(1 - within / max(total, 1e-12)))
    return float(np.mean(out))


def build(rel, pool_sw, pool_ctx, S, Zs, rng):
    """returns items for the 4 state sets and index arrays."""
    sw = [tuple(rng.choice(len(pool_sw), 2, replace=False)) for _ in range(S)]
    sw = [(pool_sw[i], pool_sw[j]) for i, j in sw]
    ctx = [(z, p) for z in Zs for p in (0, 1)]
    return sw, ctx


def fill(sw, ctx):
    """items for each of r1a,r1b,r2a,r2b in (S,K) order; tmpl index 0."""
    it = {k: [] for k in ("r1a", "r1b", "r2a", "r2b")}
    for (a, b) in sw:
        for (z, p) in ctx:
            it["r1a"].append((0, a, z, p)); it["r1b"].append((0, b, z, p))
            it["r2a"].append((0, z, a, p)); it["r2b"].append((0, z, b, p))
    return it


def run_text(a):
    im = json.load(open(f"{R31}/imageable.json", encoding="utf-8"))
    new, val = im["new"], im["val"]
    E = Enc(a.model)
    res = dict(model=a.model, S=a.S, K=12, seeds=a.seeds, rows=[])
    for rel, tm in RELS.items():
        for seed in range(a.seeds):
            rng = np.random.default_rng(5700 + 10 * seed + list(RELS).index(rel))
            Zs = list(rng.choice(new, 6, replace=False))
            rest = [n for n in new if n not in Zs]
            sw_te, ctx = build(rel, rest, new, a.S, Zs, rng)
            sw_tr, _ = build(rel, val, new, a.S, Zs, rng)
            Hs = {}
            for nm, sw in (("te", sw_te), ("tr", sw_tr)):
                it = fill(sw, ctx)
                allit = it["r1a"] + it["r1b"] + it["r2a"] + it["r2b"]
                emb = E.embed(allit, [tm])
                n = len(it["r1a"])
                for key, v in emb.items():
                    for j, rk in enumerate(("r1a", "r1b", "r2a", "r2b")):
                        Hs.setdefault((nm,) + key, {})[rk] = v[j * n:(j + 1) * n].reshape(a.S, 12, -1)
            for ln in Enc.LAYERS:
                for pool in ("all", "noun"):
                    m = ca_from(Hs[("te", ln, pool)])
                    m["CIm"] = ci_mapped(Hs[("tr", ln, pool)], Hs[("te", ln, pool)])
                    res["rows"].append(dict(rel=rel, seed=seed, layer=ln, pool=pool, **m))
            # constructed calibration (model's own part vectors u(x) = 'a x' all-token state at the denoiser-read layer)
            nouns = sorted(set(n for p in sw_te for n in p) | set(Zs))
            U = E.embed([(0, x, x, 0) for x in nouns], [("a {x}", "a {x}", "v")])  # tmpl 'a {x}' only: f placeholder
            Uv = {x: U[("den", "all")][i] for i, x in enumerate(nouns)}
            for pool_name in ("all",):
                def systems(f, g, p):
                    first, second = (f, g) if p == 0 else (g, f)
                    return dict(concat_meaning=np.concatenate([Uv[f], Uv[g]]), sum=Uv[f] + Uv[g],
                                copy_position=np.concatenate([Uv[first], Uv[second]]))
                for sysn in ("concat_meaning", "sum", "copy_position"):
                    Hc = {}
                    for rk, (fa, rr) in dict(r1a=(0, 1), r1b=(1, 1), r2a=(0, 2), r2b=(1, 2)).items():
                        arr = []
                        for (sa, sb) in sw_te:
                            row = []
                            for (z, p) in ctx:
                                s = sa if fa == 0 else sb
                                f, g = (s, z) if rr == 1 else (z, s)
                                row.append(systems(f, g, p)[sysn])
                            arr.append(row)
                        Hc[rk] = np.array(arr)
                    m = ca_from(Hc)
                    res["rows"].append(dict(rel=rel, seed=seed, layer="calib", pool=sysn, **m))
        print(rel, "done", flush=True)
    os.makedirs(R57, exist_ok=True)
    json.dump(res, open(f"{R57}/ca_text_{a.model}{a.tag}.json", "w", encoding="utf-8"), indent=1)
    for ln in ("den",):
        for pool in ("all", "noun"):
            rr = [r for r in res["rows"] if r["layer"] == ln and r["pool"] == pool]
            print(a.model, ln, pool, {k: round(float(np.mean([r[k] for r in rr])), 3) for k in ("CI", "RS", "CA", "CIm")})
    for sysn in ("concat_meaning", "sum", "copy_position"):
        rr = [r for r in res["rows"] if r["layer"] == "calib" and r["pool"] == sysn]
        print(a.model, "calib", sysn, {k: round(float(np.mean([r[k] for r in rr])), 3) for k in ("CI", "RS", "CA")})


# ------------------------------------------------------------------ generation (sana)
def run_gen(a):
    import torch
    from PIL import Image
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import e31_common as C
    im = C.imageable()
    canon, conv, axis = RELS[a.rel]
    prs = C.sample_pairs(im["new"], a.npairs, 100 + list(RELS).index(a.rel))  # E31's draw
    recs = []
    for pi, (x, y) in enumerate(prs):
        for s in range(a.seeds):
            for phr, tmpl in (("canon", canon), ("conv", conv)):
                recs.append(dict(file=f"pairs/{a.rel}/p{pi:03d}_{phr}_s{s}", rel=a.rel, axis=axis, pair=pi, phr=phr, seed=s, x=x, y=y,
                                 first=x if phr == "canon" else y, caption=tmpl.format(x=x, y=y), kind="pairs", model=a.model))
    if a.limit:
        recs = recs[:a.limit]
    os.makedirs(f"{R57}/index", exist_ok=True)
    json.dump(recs, open(f"{R57}/index/{a.model}_pairs_{a.rel}{a.tag}.json", "w", encoding="utf-8"))
    from diffusers import SanaPipeline
    pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_1600M_1024px_diffusers", torch_dtype=torch.bfloat16, local_files_only=True).to("cuda")
    pipe.vae.to(torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    todo = [r for r in recs if not os.path.exists(f"{R57}/images/{a.model}/{r['file']}{a.tag}.png")]
    print(len(recs), "records", len(todo), "to do", flush=True)
    for b in range(0, len(todo), a.bs):
        batch = todo[b:b + a.bs]
        gens = [torch.Generator("cuda").manual_seed(int(r["seed"]) + 12345) for r in batch]
        out = pipe(prompt=[r["caption"] for r in batch], generator=gens, height=1024, width=1024, num_inference_steps=20, guidance_scale=4.5).images
        for r, img in zip(batch, out):
            fn = f"{R57}/images/{a.model}/{r['file']}{a.tag}.png"
            os.makedirs(os.path.dirname(fn), exist_ok=True)
            img.resize((384, 384), Image.LANCZOS).save(fn, compress_level=6)
        print(b + len(batch), "/", len(todo), flush=True)


# ------------------------------------------------------------------ image-token state (secondary)
def run_img(a):
    """Denoiser image tokens at one fixed mid timestep and one fixed noise latent; only the prompt varies.
    Same CA pipeline (contexts = other noun x phrasing, swaps over new nouns), relation 'on', reduced S."""
    import torch
    im = json.load(open(f"{R31}/imageable.json", encoding="utf-8"))
    new = im["new"]
    dev = "cuda"
    kw = dict(local_files_only=True)
    res = dict(model=a.model, S=a.S, K=12, rows=[])
    tm = RELS["on"]
    rng = np.random.default_rng(5790)
    Zs = list(rng.choice(new, 6, replace=False))
    rest = [n for n in new if n not in Zs]
    sw, ctx = build("on", rest, new, a.S, Zs, rng)
    it = fill(sw, ctx)
    cap = {}
    if a.model in ("sd15", "sdxl"):
        from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
        R = {"sd15": "runwayml/stable-diffusion-v1-5", "sdxl": "stabilityai/stable-diffusion-xl-base-1.0"}[a.model]
        P = (StableDiffusionPipeline if a.model == "sd15" else StableDiffusionXLPipeline).from_pretrained(R, torch_dtype=torch.float16, **kw, **({"safety_checker": None} if a.model == "sd15" else {})).to(dev)
        unet = P.unet.eval(); SZ = 512
        hooks = [unet.mid_block.register_forward_hook(lambda m, i, o: cap.__setitem__("mid", (o[0] if isinstance(o, tuple) else o).flatten(2).transpose(1, 2)))]
        T = 500
        def run(prompts):
            with torch.no_grad():
                if a.model == "sd15":
                    pe, _ = P.encode_prompt(prompts, dev, 1, False)
                    lat = torch.randn(1, 4, SZ // 8, SZ // 8, generator=torch.Generator().manual_seed(0)).to(dev).half().expand(len(prompts), -1, -1, -1)
                    unet(lat, T, encoder_hidden_states=pe)
                else:
                    pe, _, ppe, _ = P.encode_prompt(prompts, device=dev, num_images_per_prompt=1, do_classifier_free_guidance=False)
                    lat = torch.randn(1, 4, SZ // 8, SZ // 8, generator=torch.Generator().manual_seed(0)).to(dev).half().expand(len(prompts), -1, -1, -1)
                    ids = torch.tensor([[SZ, SZ, 0, 0, SZ, SZ]], device=dev, dtype=torch.float16).expand(len(prompts), -1)
                    unet(lat, T, encoder_hidden_states=pe, added_cond_kwargs=dict(text_embeds=ppe, time_ids=ids))
            return cap["mid"].float()
    elif a.model == "pixart":
        from diffusers import PixArtSigmaPipeline
        P = PixArtSigmaPipeline.from_pretrained("PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", torch_dtype=torch.float16, **kw).to(dev)
        tr = P.transformer.eval(); SZ = 512
        hooks = [tr.transformer_blocks[13].register_forward_hook(lambda m, i, o: cap.__setitem__("mid", o[0] if isinstance(o, tuple) else o))]
        ab = P.scheduler.alphas_cumprod.float()
        def run(prompts):
            with torch.no_grad():
                pe, pm, _, _ = P.encode_prompt(prompts, do_classifier_free_guidance=False, device=dev, max_sequence_length=300)
                eps = torch.randn(1, 4, SZ // 8, SZ // 8, generator=torch.Generator().manual_seed(0)).to(dev)
                lat = (ab[500].sqrt() * 0 + (1 - ab[500]).sqrt() * eps).half().expand(len(prompts), -1, -1, -1)
                tr(lat, encoder_hidden_states=pe, encoder_attention_mask=pm, timestep=torch.full((len(prompts),), 500, device=dev),
                   added_cond_kwargs={"resolution": None, "aspect_ratio": None}, return_dict=False)
            return cap["mid"].float()
    elif a.model in ("lumina", "sana"):
        if a.model == "lumina":
            from diffusers import Lumina2Pipeline
            P = Lumina2Pipeline.from_pretrained("Alpha-VLLM/Lumina-Image-2.0", torch_dtype=torch.bfloat16, **kw).to(dev)
            tr = P.transformer.eval(); SZ = 512
            holder = {}
            hooks = [tr.layers[13].register_forward_hook(lambda m, i, o: cap.__setitem__("mid", o[0] if isinstance(o, tuple) else o))]
            def run(prompts):
                with torch.no_grad():
                    pe, pm, _, _ = P.encode_prompt(prompts, do_classifier_free_guidance=False, device=dev, max_sequence_length=256)
                    lat = torch.randn(1, 16, SZ // 8, SZ // 8, generator=torch.Generator().manual_seed(0)).to(dev).bfloat16().expand(len(prompts), -1, -1, -1)
                    tr(lat, timestep=torch.full((len(prompts),), 0.5, device=dev, dtype=torch.bfloat16), encoder_hidden_states=pe.to(torch.bfloat16), encoder_attention_mask=pm, return_dict=False)
                    n_img = (SZ // 16) ** 2
                    L = pm.sum(1).tolist()
                    x = cap["mid"].float()
                    return torch.stack([x[b, L[b]:L[b] + n_img] for b in range(len(prompts))])
        else:
            from diffusers import SanaPipeline
            P = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_1600M_1024px_diffusers", torch_dtype=torch.bfloat16, **kw).to(dev)
            tr = P.transformer.eval(); SZ = 512
            nb = len(tr.transformer_blocks)
            hooks = [tr.transformer_blocks[nb // 2].register_forward_hook(lambda m, i, o: cap.__setitem__("mid", o[0] if isinstance(o, tuple) else o))]
            def run(prompts):
                with torch.no_grad():
                    pe, pm, _, _ = P.encode_prompt(prompts, do_classifier_free_guidance=False, device=dev, max_sequence_length=300)
                    ch = tr.config.in_channels
                    lat = torch.randn(1, ch, SZ // 32, SZ // 32, generator=torch.Generator().manual_seed(0)).to(dev).bfloat16().expand(len(prompts), -1, -1, -1)
                    tr(lat, encoder_hidden_states=pe, encoder_attention_mask=pm, timestep=torch.full((len(prompts),), 500, device=dev), return_dict=False)
                return cap["mid"].float()
    def pooled(x):  # (B, N, d) tokens -> 4x4 grid average, flattened (keeps spatial layout)
        B, N, d = x.shape
        g = int(round(N ** 0.5))
        y = x.reshape(B, g, g, d).permute(0, 3, 1, 2)
        y = torch.nn.functional.adaptive_avg_pool2d(y, 4)
        return y.reshape(B, -1).cpu().numpy()
    def mean_tok(x):
        return x.mean(1).cpu().numpy()
    allit = it["r1a"] + it["r1b"] + it["r2a"] + it["r2b"]
    texts = [caption(tm, f, g, p) for _, f, g, p in allit]
    outs = {"grid4": [], "mean": []}
    for s in range(0, len(texts), 16):
        x = run(texts[s:s + 16])
        outs["grid4"].append(pooled(x)); outs["mean"].append(mean_tok(x))
    n = len(it["r1a"])
    for pool in outs:
        v = np.concatenate(outs[pool])
        H = {rk: v[j * n:(j + 1) * n].reshape(a.S, 12, -1) for j, rk in enumerate(("r1a", "r1b", "r2a", "r2b"))}
        m = ca_from(H)
        res["rows"].append(dict(rel="on", seed=0, layer="mid", pool="img_" + pool, **m))
        print(a.model, pool, m, flush=True)
    os.makedirs(R57, exist_ok=True)
    json.dump(res, open(f"{R57}/ca_img_{a.model}.json", "w", encoding="utf-8"), indent=1)


# ------------------------------------------------------------------ aggregation
def run_agg(a):
    from scipy.stats import spearmanr
    L = []
    # placement: E31/E35 numbers reused (d1 metrics at thr 0.35) + sana from e57
    src = {"sd15": f"{R31}/d1_metrics_thr0.35.json", "sdxl": f"{R31}/sdxl_d1_metrics_thr0.35.json",
           "pixart": f"{R31}/d1_metrics_pixart_thr0.35.json", "lumina": f"{R31}/d1_metrics_lumina_thr0.35.json",
           "sana": f"{R57}/d1_metrics_sana_thr0.35.json"}
    plc = {}
    for m, f in src.items():
        if not os.path.exists(f):
            continue
        rows = [r for r in json.load(open(f, encoding="utf-8"))["rows"] if r["kind"] == "pairs"]
        both = [r["conv_both_correct"] for r in rows if r["phr"] == "conv" and r["conv_both_correct"] is not None]
        acc = [r["rel_acc"] for r in rows]
        accv = [r["rel_acc"] for r in rows if r["phr"] == "conv"]
        det = [r["both"] for r in rows]
        plc[m] = dict(both_phr=float(np.mean(both)), rel_acc=float(np.mean(acc)), rel_acc_conv=float(np.mean(accv)), detect=float(np.mean(det)),
                      n=int(sum(r["n"] for r in rows)))
    L.append("PLACEMENT (E31 scoring, thr 0.35, mean over on/above/left; both_phr = P(figure correct in canon AND conv | both detected in both), rel_acc = figure-correct share over canon+conv, conv = converse only)")
    L.append(f"{'model':8s} {'both_phr':>9s} {'rel_acc':>8s} {'acc_conv':>9s} {'detect':>7s} {'n_img':>6s}")
    for m, d in plc.items():
        L.append(f"{m:8s} {d['both_phr']:9.3f} {d['rel_acc']:8.3f} {d['rel_acc_conv']:9.3f} {d['detect']:7.3f} {d['n']:6d}")
    ca = {}
    for m in MODELS:
        f = f"{R57}/ca_text_{m}.json"
        if os.path.exists(f):
            ca[m] = json.load(open(f, encoding="utf-8"))["rows"]
    def mean(m, layer, pool, k):
        r = [x[k] for x in ca[m] if x["layer"] == layer and x["pool"] == pool]
        return float(np.mean(r)), float(np.std(r))
    L.append("")
    L.append("CA OF THE TEXT-CONDITIONING STATE at the layer the denoiser reads ('den'); mean over 3 relations x 3 seeds (sd in brackets)")
    L.append(f"{'model':8s} {'pool':5s} {'CI':>14s} {'RS':>14s} {'CA':>14s} {'CIm(mapped)':>14s}")
    for m in ca:
        for pool in ("all", "noun"):
            s = [mean(m, "den", pool, k) for k in ("CI", "RS", "CA", "CIm")]
            L.append(f"{m:8s} {pool:5s} " + " ".join(f"{u:6.3f}({v:5.3f})" for u, v in s))
    L.append("")
    L.append("CALIBRATION (constructed, same pipeline, each model's own part vectors)")
    for m in ca:
        L.append(m + ": " + "; ".join(f"{sn} CA={mean(m, 'calib', sn, 'CA')[0]:.3f} CI={mean(m, 'calib', sn, 'CI')[0]:.3f} RS={mean(m, 'calib', sn, 'RS')[0]:.3f}"
                                      for sn in ("concat_meaning", "sum", "copy_position")))
    L.append("")
    L.append("CA CURVES over layers (mean CA; layers q25,q50,q75,Lm1,L,den)")
    for m in ca:
        for pool in ("all", "noun"):
            L.append(f"{m:8s} {pool:5s} " + " ".join(f"{ln}={mean(m, ln, pool, 'CA')[0]:.3f}" for ln in Enc.LAYERS))
    # image-token secondary
    imgs = {}
    for m in MODELS:
        f = f"{R57}/ca_img_{m}.json"
        if os.path.exists(f):
            imgs[m] = json.load(open(f, encoding="utf-8"))["rows"]
    if imgs:
        L.append("")
        L.append("SECONDARY: CA of denoiser image tokens at a fixed mid block/timestep and fixed noise (rel 'on', one seed)")
        for m, rr in imgs.items():
            L.append(m + ": " + "; ".join(f"{r['pool']} CI={r['CI']:.3f} RS={r['RS']:.3f} CA={r['CA']:.3f}" for r in rr))
    # Spearman
    L.append("")
    L.append("SPEARMAN rho(CA, placement) across models")
    verdict = []
    ms = [m for m in ca if m in plc]
    L.append(f"models: {ms} (n={len(ms)})")
    rhos = {}
    for pool in ("all", "noun"):
        x = [mean(m, "den", pool, "CA")[0] for m in ms]
        for pn in ("both_phr", "rel_acc", "rel_acc_conv"):
            y = [plc[m][pn] for m in ms]
            if len(ms) >= 3:
                r, p = spearmanr(x, y)
                rhos[(pool, pn)] = float(r)
                L.append(f"  CA[{pool}] vs {pn}: rho={r:.3f} (p={p:.3f})")
        xm = [mean(m, "den", pool, "CIm")[0] for m in ms]
        if len(ms) >= 3:
            r, _ = spearmanr(xm, [plc[m]["both_phr"] for m in ms]); L.append(f"  CIm[{pool}] vs both_phr: rho={r:.3f}")
            r, _ = spearmanr([mean(m, "den", pool, "CI")[0] for m in ms], [plc[m]["both_phr"] for m in ms]); L.append(f"  CI[{pool}] vs both_phr: rho={r:.3f}")
    ims = [m for m in imgs if m in plc]
    for pool in ("img_grid4", "img_mean"):
        if len(ims) >= 3:
            x = [[r for r in imgs[m] if r["pool"] == pool][0]["CA"] for m in ims]
            r, _ = spearmanr(x, [plc[m]["both_phr"] for m in ims]); L.append(f"  CA[{pool}] (n={len(ims)}) vs both_phr: rho={r:.3f}")
    L.append("")
    L.append("PRE-REGISTERED PREDICTIONS (PLAN_R12 E57)")
    n_ok = len(ms) >= 5
    primary = rhos.get(("all", "both_phr"))
    alt = rhos.get(("noun", "both_phr"))
    L.append(f"P1: rho(CA of conditioning state, both-phrasing placement) >= 0.7 over >= 5 models: n_models={len(ms)} ({'n>=5 met' if n_ok else 'n<5: registered condition NOT met'});"
             f" rho(all-token)={primary}, rho(noun-token)={alt}")
    if primary is not None:
        best = max(primary, alt if alt is not None else -9)
        L.append("   verdict P1 (all-token CA, the headline pool): " + ("SUPPORTED (rho >= 0.7)" if primary >= 0.7 else "NOT supported" + (" and AGAINST (rho < 0.3)" if primary < 0.3 else " (0.3 <= rho < 0.7)")))
        L.append("   verdict P1 (noun-token CA): " + ("SUPPORTED (rho >= 0.7)" if (alt or -9) >= 0.7 else "NOT supported" + (" and AGAINST (rho < 0.3)" if (alt if alt is not None else 0) < 0.3 else " (0.3 <= rho < 0.7)")))
    sd = plc.get("sd15", {})
    for m in ("lumina", "sana", "flux"):
        if m in plc and sd:
            L.append(f"P2: {m} both-phrasing placement {plc[m]['both_phr']:.3f} vs SD1.5 {sd['both_phr']:.3f} (>? {'YES' if plc[m]['both_phr'] > sd['both_phr'] else 'NO'}); "
                     f"rel_acc {plc[m]['rel_acc']:.3f} vs {sd['rel_acc']:.3f}; literal 0.56: {'above' if plc[m]['both_phr'] > 0.56 else 'below'} (both_phr), {'above' if plc[m]['rel_acc'] > 0.56 else 'below'} (rel_acc)")
        elif m == "flux":
            L.append("P2: flux: not run (FLUX.1-schnell weights are not in the cache; repository gated for this account; no license accepted)")
    txt = "\n".join(L)
    print(txt)
    os.makedirs(R57, exist_ok=True)
    open(f"{R57}/summary.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["text", "gen", "img", "agg"])
    ap.add_argument("--model", default="sd15")
    ap.add_argument("--S", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rel", default="on")
    ap.add_argument("--npairs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.part == "gen":
        a.seeds = 2 if a.seeds == 3 else a.seeds
    {"text": run_text, "gen": run_gen, "img": run_img, "agg": run_agg}[a.part](a)
