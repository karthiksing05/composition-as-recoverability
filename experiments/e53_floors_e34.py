"""E53(b), E34: rerun of the E34 protocol (e34_relative_places.run_system, or e35_dit for the DiTs) with an added
shuffled-role reference.  E34.score is wrapped: the same features X are probed a second time with the role labels of the
fit and validation wholes swapped at random within each whole (probability .5, fixed mask), scored on the true roles of fresh
wholes.  The extra columns <key>_shuf (rec_*, role_*) are stored beside the original columns, so the output files are
E34's files plus the floor.  Kappa against the floor: (rec - rec_shuf) / (ref_concat - rec_shuf)."""
import argparse, os, sys
import numpy as np
import e4_pretrained as E
import e8_vision as V
import e30_diffusion_photos as E30
import e34_relative_places as E34

_orig = E34.score


def score_shuf(X, n, Tm, sp, cidx):
    rows = _orig(X, n, Tm, sp, cidx)
    r = np.random.default_rng(5300)
    sp2 = dict(sp)
    for k in ("fit", "val"):
        m = r.random(len(sp[k][0])) < 0.5
        a, b = np.asarray(sp[k][0]), np.asarray(sp[k][1])
        sp2[k] = [np.where(m, b, a), np.where(m, a, b)]
    rows2 = _orig(X, n, Tm, sp2, cidx)
    for code, row in rows.items():
        for k, v in rows2[code].items():
            if k.startswith(("rec_", "role_")):
                row[k + "_shuf"] = v
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)  # encoder name, sd15, pixart or lumina
    ap.add_argument("--seeds", default="0+1+2")
    ap.add_argument("--outdir", default="/coc/flash10/ksingara3/compositionality-theory/experiments/results/e53/e34_shuf")
    ap.add_argument("--bs", type=int, default=0)  # image batch size for the encoders (the original is 32); features do not depend on it
    a = ap.parse_args()
    E34.score = score_shuf
    if a.bs:
        import functools; E34.enc_extract = functools.partial(E34.enc_extract, bs=a.bs)
        import e53_smallbatch; e53_smallbatch.patch(a.bs)
    E.ALPHAS = np.logspace(-3, 9, 25)
    os.makedirs(a.outdir, exist_ok=True)
    images, labels = V.load_images()
    D = None
    if a.system == "sd15":
        D = E30.Diff("sd15", 512, "cuda")
    elif a.system in ("pixart", "lumina"):
        import e35_dit as ED
        E30.TS = (100, 300, 500)
        E30.extract = ED.extract
        E34.sd_extract = ED.moved_extract
        D = ED.DiT(a.system, 512, "cuda")
    for seed in map(int, a.seeds.split("+")):
        E34.run_system(a.system, seed, images, labels, a.outdir, D)
