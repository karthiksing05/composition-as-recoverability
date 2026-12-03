"""E61 (round 13, Phase A3): SANA-1600M (linear-attention DiT, DC-AE f32 latents, Gemma-2-2B captions, flow matching)
through the E35 protocol that PixArt-Sigma and Lumina-Image-2.0 went through (E30 states + random-weight control + diffusion
classifier, E34 moved photographs).  Everything but the model interface is imported unchanged from e35_dit / e30 / e34 / e8 / e17:
splits, pair draws, part codes, PCA targets, ridge, kappa, readouts, layer/timestep selection on validation parts, captions,
timestep grid, noise seeds.  The three functions extract / moved_extract / run_classifier below are line-for-line copies of
e35_dit's, with ONE change: the latent grid is res // D.down (SANA's DC-AE downsamples 32x; SD / PixArt / Lumina 8x) instead of res // 8.

SANA interface (diffusers SanaPipeline):
  state    image tokens (patch 1, so a 16 x 16 grid at 512 px) after transformer blocks 4, 9, 14, 19 of 20 (named mid, up0, up1, up2)
  noise    rectified flow, x_t = (1 - s) x0 + s eps, s = t / 1000; the transformer takes timestep t (config timestep_scale = 1) and
           predicts v = eps - x0 (flow_prediction: x0 = x_t - s v)
  latent   DC-AE latent * 0.41407 (32 channels, no shift)
  caption  empty caption for states; E17's captions for the classifier (no complex human instruction; max 300 tokens)
usage: e61_sana.py --task trained|random|classifier|moved --seeds 0+1+2 [--res 512] [--outdir DIR] [--smoke]
"""
import argparse, io, json, os
import numpy as np
import torch
from PIL import Image
import e4_pretrained as E
import e8_vision as V
import e17_encoder_behavior as B
import e30_diffusion_photos as E30
import e34_relative_places as E34

REPO = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
NAMES = ("mid", "up0", "up1", "up2")


class SanaDiT:
    key = "sana"
    down = 32

    def __init__(self, res, dev):
        from diffusers import SanaPipeline
        self.res, self.dev = res, dev
        pipe = SanaPipeline.from_pretrained(REPO, torch_dtype=torch.bfloat16, local_files_only=True)
        self.dtype = torch.bfloat16
        nb = len(pipe.transformer.transformer_blocks)
        self.blk_idx = [("transformer_blocks", nb * k // 4 - 1) for k in (1, 2, 3, 4)]
        self.pipe = pipe.to(dev)
        self.vae = pipe.vae.to(torch.float32)
        self.sf = self.vae.config.scaling_factor
        self.shift = 0.0
        self.C = self.vae.config.latent_channels
        self.unets = {"trained": pipe.transformer.eval()}
        self.cache = {}
        print("SANA blocks", nb, self.blk_idx, "latent channels", self.C, "scale", self.sf, flush=True)

    def random_unet(self):
        if "random" not in self.unets:
            torch.manual_seed(0)
            t = self.unets["trained"]
            self.unets["random"] = type(t).from_config(t.config).eval().to(self.dev, torch.float32)
        return self.unets["random"]

    @torch.no_grad()
    def cond(self, prompts, n):
        key = (tuple(prompts), n)
        if key in self.cache:
            return self.cache[key]
        pe, pm, _, _ = self.pipe.encode_prompt(prompts, do_classifier_free_guidance=False, device=self.dev, max_sequence_length=300)
        c = dict(encoder_hidden_states=pe, encoder_attention_mask=pm)
        if len(prompts) == 1 and n > 1:
            c = {k: v.expand(n, *v.shape[1:]) for k, v in c.items()}
        if len(prompts) == 1:
            self.cache[key] = c
        return c

    slice_cond = staticmethod(lambda c, n: {k: v[:n] for k, v in c.items()})
    cat_cond = staticmethod(lambda cs: {k: torch.cat([c[k] for c in cs]) for k in cs[0]})

    @torch.no_grad()
    def latents(self, ims):
        x = np.stack([np.asarray(im.resize((self.res, self.res), Image.BICUBIC), np.float32) / 127.5 - 1 for im in ims])
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.dev)
        z = torch.cat([self.vae.encode(x[i:i + 8]).latent for i in range(0, len(x), 8)])
        return (z - self.shift) * self.sf

    def noisy(self, x0, t, eps):
        s = t / 1000.0
        return (1 - s) * x0 + s * eps

    def target(self, x0, eps):
        return eps - x0

    def forward(self, u, xt, t, c):
        B_ = xt.shape[0]
        dt = next(u.parameters()).dtype
        cc = {k: (v.to(dt) if v.is_floating_point() else v) for k, v in c.items()}
        o = u(xt.to(dt), timestep=torch.full((B_,), float(t), device=self.dev, dtype=torch.float32), return_dict=False, **cc)[0]
        return o.float()

    def hooks(self, u, cap):
        hs = []
        for name, (attr, i) in zip(NAMES, self.blk_idx):
            def fn(m, inp, o, name=name):
                x = o[0] if isinstance(o, tuple) else o
                g = int(round(x.shape[1] ** 0.5))
                cap[name] = x.reshape(x.shape[0], g, g, x.shape[2]).permute(0, 3, 1, 2)
            hs.append(getattr(u, attr)[i].register_forward_hook(fn))
        return hs


@torch.no_grad()
def extract(D, ims, sources, ts, bs=32):
    out = {"latent": {}}
    for s in sources:
        out[s] = {}
    g = torch.Generator().manual_seed(E30.NOISE_SEED)
    h = D.res // D.down
    eps = torch.randn(1, D.C, h, h, generator=g).to(D.dev)
    cap, hooks = {}, []
    for s in sources:
        u = D.unets[s] if s != "random" else D.random_unet()
        hooks += D.hooks(u, cap)
    ec = {s: D.cond([""], bs) for s in sources}
    for s0 in range(0, len(ims), bs):
        x0 = D.latents(ims[s0:s0 + bs])
        B_ = len(x0)
        for nm, v in (("Mlat", x0.mean((2, 3))), ("Glat", E30.quad(x0)), ("Qlat", E30.cells(x0)),
                       ("Rlat", E30.cells(x0, 8)), ("Slat", E30.cells(x0, 16))):
            out["latent"].setdefault(nm, []).append(v.float().cpu().numpy())
        for s in sources:
            u = D.unets[s]
            for t in ts:
                cap.clear()
                D.forward(u, D.noisy(x0, t, eps), t, D.slice_cond(ec[s], B_))
                for name, f in cap.items():
                    f = f.float()
                    out[s].setdefault(f"M{t}_{name}", []).append(f.mean((2, 3)).cpu().numpy())
                    out[s].setdefault(f"G{t}_{name}", []).append(E30.quad(f).cpu().numpy())
    for hk in hooks:
        hk.remove()
    return {s: {k: np.concatenate(v) for k, v in d.items()} for s, d in out.items()}


@torch.no_grad()
def moved_extract(D, ims, boxes, shuf, ts, bs=24):
    out, cap = {}, {}
    u = D.unets["trained"]
    hooks = D.hooks(u, cap)
    g = torch.Generator().manual_seed(E30.NOISE_SEED)
    h = D.res // D.down
    eps = torch.randn(1, D.C, h, h, generator=g).to(D.dev)
    c = D.cond([""], bs)
    for s0 in range(0, len(ims), bs):
        x0 = D.latents(ims[s0:s0 + bs]); B_ = len(x0)
        for t in ts:
            cap.clear()
            D.forward(u, D.noisy(x0, t, eps), t, D.slice_cond(c, B_))
            for name, f in cap.items():
                f = f.float()
                d = E34.readouts(f, boxes[s0:s0 + bs], shuf[s0:s0 + bs], (2, 4))
                d["M"] = f.mean((2, 3))
                for k, v in d.items():
                    out.setdefault((k, f"{t}_{name}"), []).append(v.half().cpu())
    for hk in hooks:
        hk.remove()
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def run_classifier(D, seed, images, labels, outdir, name, n_pairs, n_t, bs=8):
    names = B.class_names()
    rng = np.random.default_rng(seed)
    cls = rng.permutation(200)
    fresh_cls = [int(c) for c in cls[150:200] if names[c]]
    rng2 = np.random.default_rng(10_000 + seed)
    pool = {c: list(np.where(labels == c)[0]) for c in fresh_cls}
    u = D.unets["trained"]
    tgrid = np.linspace(50, 950, n_t).round().astype(int)
    h = D.res // D.down
    for rel in B.SLOTS:
        ca = rng2.choice(fresh_cls, B.N_PAIRS); cb = np.array([rng2.choice([c for c in fresh_cls if c != a]) for a in ca])
        cz = np.array([rng2.choice([c for c in fresh_cls if c not in (a, b)]) for a, b in zip(ca, cb)])
        ia = [int(rng2.choice(pool[c])) for c in ca]; ib = [int(rng2.choice(pool[c])) for c in cb]
        n = n_pairs
        fn = os.path.join(outdir, f"{name}_classifier_s{seed}_{rel}.json")
        if os.path.exists(fn):
            continue
        pil = lambda i: Image.open(io.BytesIO(images[i])).convert("RGB")
        x = [names[c] for c in ca[:n]]; y = [names[c] for c in cb[:n]]; z = [names[c] for c in cz[:n]]
        order = np.arange(n) % 2
        good = [B.caption(rel, x[i], y[i], 0) if o == 0 else B.caption(rel, y[i], x[i], 1) for i, o in enumerate(order)]
        swap = [B.caption(rel, y[i], x[i], 0) if o == 0 else B.caption(rel, x[i], y[i], 1) for i, o in enumerate(order)]
        wrong = [B.caption(rel, x[i], z[i], 0) if o == 0 else B.caption(rel, z[i], x[i], 1) for i, o in enumerate(order)]
        err = np.zeros((n, 3, len(tgrid)), np.float32)
        g = torch.Generator(device="cpu").manual_seed(777 + seed)
        for s0 in range(0, n, bs):
            sl = slice(s0, min(n, s0 + bs)); Bn = sl.stop - sl.start
            x0 = D.latents([V.compose(rel, pil(a), pil(b)) for a, b in zip(ia[sl], ib[sl])])
            c = D.cat_cond([D.cond(caps[sl], Bn) for caps in (good, swap, wrong)])
            for ti, t in enumerate(tgrid):
                eps = torch.randn(Bn, D.C, h, h, generator=g).to(D.dev)
                xt = D.noisy(x0, int(t), eps)
                o = D.forward(u, xt.repeat(3, 1, 1, 1), int(t), c)
                tg = D.target(x0, eps).repeat(3, 1, 1, 1)
                e = ((o - tg) ** 2).mean((1, 2, 3)).view(3, Bn).cpu().numpy()
                err[sl, :, ti] = e.T
        m = err.mean(2)
        res = dict(model=name, seed=seed, rel=rel, n_pairs=n, n_t=len(tgrid), res=D.res, n_classes=len(fresh_cls),
                   roles=float((m[:, 0] < m[:, 1]).mean()), roles_first=float((m[order == 0, 0] < m[order == 0, 1]).mean()),
                   roles_second=float((m[order == 1, 0] < m[order == 1, 1]).mean()), identity=float((m[:, 0] < m[:, 2]).mean()),
                   roles_by_t=[float((err[:, 0, k] < err[:, 1, k]).mean()) for k in range(len(tgrid))],
                   identity_by_t=[float((err[:, 0, k] < err[:, 2, k]).mean()) for k in range(len(tgrid))],
                   t_grid=[int(t) for t in tgrid], mean_err=m.mean(0).tolist())
        print(res["model"], rel, {k: round(v, 3) for k, v in res.items() if k in ("roles", "roles_first", "roles_second", "identity")}, flush=True)
        with open(fn, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["trained", "random", "classifier", "moved"])
    ap.add_argument("--seeds", default="0+1+2")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--ts", default="100+300+500")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n-pairs", type=int, default=400)
    ap.add_argument("--n-t", type=int, default=25)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    E30.SMOKE = E34.SMOKE = a.smoke
    E30.TS = tuple(map(int, a.ts.split("+")))
    E30.extract = extract
    E34.sd_extract = moved_extract
    E.ALPHAS = np.logspace(-3, 9, 25)
    os.makedirs(a.outdir, exist_ok=True)
    images, labels = V.load_images()
    D = SanaDiT(a.res, "cuda")
    name = "sana" + (f"-{a.res}" if a.res != 512 else "")
    for seed in map(int, a.seeds.split("+")):
        if a.task == "classifier":
            run_classifier(D, seed, images, labels, a.outdir, name, 24 if a.smoke else a.n_pairs, 4 if a.smoke else a.n_t)
        elif a.task == "moved":
            E34.run_system(name, seed, images, labels, a.outdir, D)
        else:
            E30.run_states(D, a.task, seed, images, labels, a.outdir, name)
