"""E54 stages 0-1 driver: data checks, shared encoder, R0/R1/R2 on W, ID, S1-S5 (L, S, T).  Compute nodes only (sbatch/srun).
usage: python e54_smoke.py --V 8 --scale 0.1 --seed 0 [--fmts L,S,T] [--steps 3000]
Results: results/e54/stage1_V{V}_sc{scale}_s{seed}.json (+ perception / checks json).  Resumable: encoder and system checkpoints are
cached in data_ext/e54/ (not committed); finished (fmt, system) blocks in the result json are skipped."""
import argparse, json, os, time
import numpy as np
import torch
import e54_data as D
import e54_encoder as En
import e54_ref as R
import e54_eval as Ev

ROOT = "/coc/flash10/ksingara3/compositionality-theory"
FMT_ID = dict(L=1, S=2, T=3)
KIND_ID = dict(r0=0, r1=1, r2=2)


def checks(parts, world, rng):
    out = {}
    ids = np.concatenate([D.bundle_ids(parts["attr"][k]) for k in ("train", "probe", "val", "add", "test")])
    out["attr_bundles_unique"] = bool(len(ids) == len(set(ids.tolist())))
    out["attr_train_values_covered"] = bool(all(len(set(parts["attr"]["train"][:, a].tolist())) == D.NV for a in range(D.NA)))
    z = np.concatenate([parts["glyph"][k] for k in ("train", "probe", "val", "add", "test")])
    G = world.glyph(z).reshape(len(z), -1)
    d = ((G[:, None] - G[None]) ** 2).sum(-1) + np.eye(len(z)) * 1e9
    out["glyph_min_pair_l2"] = float(np.sqrt(d.min()))
    out["glyph_injective_on_parts"] = bool(d.min() > 1e-6)
    # position-only control on occlusion scenes (and moved / fixed for reference): predict the figure from the pair's box coordinates only
    from sklearn.neural_network import MLPClassifier
    for v in D.VARIANTS:
        raw = D.gen_S(rng, world, rng.normal(size=(4000, 8)), rng.normal(size=(4000, 8)), v)
        X, y = [], []
        for i in range(len(raw["feat"])):
            pair = [s for s in range(3) if raw["feat"][i, s, 2] > 0.5]            # drop the small distractor
            X.append(raw["feat"][i, pair, :3].reshape(-1)); y.append(int(raw["fig"][i] == pair[0]))
        X, y = np.array(X), np.array(y)
        clf = MLPClassifier((64, 64), max_iter=300, random_state=0).fit(X[:3000], y[:3000])
        out[f"position_only_mlp_acc_{v}"] = float(clf.score(X[3000:], y[3000:]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--V", type=int, default=8); ap.add_argument("--scale", type=float, default=0.1); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fmts", default="L,S,T"); ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--suffix", default="", help="result/ckpt tag suffix (a1 = Amendment A1 held-out pairings)"); ap.add_argument("--kinds", default="r0,r1,r2"); ap.add_argument("--rel", action="store_true", help="DIAGNOSTIC: position-free L assigner"); ap.add_argument("--enc_steps", type=int, default=6000)
    a = ap.parse_args()
    dev = "cuda"
    tag = f"V{a.V}_sc{a.scale}_s{a.seed}" + (f"_{a.suffix}" if a.suffix else "")
    os.makedirs(f"{ROOT}/experiments/results/e54", exist_ok=True)
    outp = f"{ROOT}/experiments/results/e54/stage1_{tag}.json"
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    log = lambda *s: print(time.strftime("%H:%M:%S"), *s, flush=True)
    save = lambda: json.dump(res, open(outp, "w"), indent=1, default=float)
    parts = D.make_parts(a.V); world = D.world()
    enc = En.train_encoder(world, parts["glyph"]["single"], dev, steps=a.enc_steps, path=f"{ROOT}/data_ext/e54/enc_s{a.seed}.pt")
    for p in enc.parameters():
        p.requires_grad_(False)
    ctx = dict(dev=dev, enc=enc, world=world, parts=parts, pairs=D.split_pairs(a.V), V=a.V, ckdir=f"{ROOT}/data_ext/e54/ckpt_{tag}")
    if "perception" not in res:
        res["perception"] = En.perception(enc, world, parts["glyph"]["single"], parts["glyph"]["test"], dev)
        log("perception", res["perception"]); save()
    if "checks" not in res:
        res["checks"] = checks(parts, world, np.random.default_rng(54_777)); log("checks", res["checks"]); save()
    for fmt in a.fmts.split(","):
        rngt = np.random.default_rng(54_800 + a.seed * 10 + FMT_ID[fmt])
        btrain = Ev.train_wholes(ctx, fmt, rngt, int(20000 * a.scale))
        for kind in a.kinds.split(","):
            key = f"{fmt}/{kind}" + ("_rel" if a.rel else "")
            if key in res:
                continue
            log("==", key, "train n", btrain["n"])
            sysm = R.load_or_train(ctx, fmt, kind, btrain, a.steps, a.seed, f"n{btrain['n']}_st{a.steps}", log, rel=a.rel)
            rr = lambda t: np.random.default_rng(54_000_000 + a.seed * 1000 + FMT_ID[fmt] * 100 + t)   # same wholes for every system
            r = {}
            r["W"] = Ev.track_W(ctx, fmt, sysm, rr(1)); log(key, "W", {k: round(v["acc"], 3) for k, v in r["W"].items()})
            r["S1"] = Ev.track_S1(ctx, fmt, sysm, rr(2)); log(key, "S1", r["S1"])
            r["S2"] = Ev.track_S2(ctx, fmt, sysm, rr(3)); log(key, "S2", r["S2"]["summary"])
            if fmt == "L":
                r["S3"] = Ev.track_S3(ctx, fmt, sysm, rr(4)); log(key, "S3", r["S3"])
            rnd = None if kind == "r0" else R.Sys(fmt, kind, 777, rel=a.rel).to(dev).eval()
            r["S5"] = Ev.track_S5(ctx, fmt, sysm, rr(5), rnd); log(key, "S5", {k: round(v["kappa_sem"], 3) for k, v in r["S5"].items()})
            if kind != "r0":
                r["S4"] = Ev.track_S4(ctx, fmt, sysm, btrain, rr(6)); log(key, "S4", {m: (round(v["drop"], 3), round(v["added_after"], 3)) for m, v in r["S4"].items()})
            res[key] = r; save()
    log("done", outp)


if __name__ == "__main__":
    main()
