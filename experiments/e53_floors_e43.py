"""E53(b), E43: shuffled-role floor on the E43 features.  Features are not cached in results/e43, so pass 1 of
e43_falsifier.run is replayed (same nouns, pairs, prompts, codes; layers restricted to the layers E43 selected for
the whole and period probes, selection fixed from the E43 JSON) and the pass2 hook probes the same features a second time
with role labels (figure/ground part codes) of the fit and validation wholes swapped within each whole with probability .5
(fixed mask), scored on the true roles of the fresh nouns.  Output: E43's pass-1 rows (reproduction check) + shuf_rows."""
import argparse, gc, json, os
import numpy as np
import torch
import e43_falsifier as F
import e4_pretrained as E


def pass2_factory(sels):
    def pass2(ctx):
        dev, store, Tcodes, idx, out, seed = ctx["dev"], ctx["store"], ctx["Tcodes"], ctx["idx"], ctx["out"], ctx["seed"]
        rows = []
        for rel, st in store.items():
            Fa, Va, ph = st["Fa"], st["Va"], st["ph"]
            fresh = np.setdiff1d(np.arange(len(ph)), np.r_[Fa, Va])
            Rc, Rv = fresh[ph[fresh] == 0], fresh[ph[fresh] == 1]
            rng = np.random.default_rng(5300 + seed)
            mF = rng.random(len(Fa)) < 0.5; mV = rng.random(len(Va)) < 0.5
            for fs, (li, cname) in sels.items():
                T = Tcodes[(cname, li)]
                Tt = {"fig": T[[idx[x] for x in st["fig"]]], "gnd": T[[idx[x] for x in st["gnd"]]]}
                X = st["H"][(fs, li)]
                pr = F.Probe(X, Fa, Va, dev)
                for tn, on in (("fig", "gnd"), ("gnd", "fig")):
                    row = dict(model=ctx["name"], seed=seed, rel=rel, state=fs, layer=li, code=cname, target=tn)
                    for tag, (tf, tv) in (("true", (Tt[tn][Fa], Tt[tn][Va])),
                                          ("shuf", (np.where(mF[:, None], Tt[on][Fa], Tt[tn][Fa]), np.where(mV[:, None], Tt[on][Va], Tt[tn][Va])))):
                        sol = pr.solve(tf, tv)
                        for k, R in (("can", Rc), ("conv", Rv)):
                            rec, role = F.score(pr.predict(X, R, sol), Tt[tn][R], Tt[on][R])
                            row[f"rec_{k}_{tag}"], row[f"role_{k}_{tag}"] = rec, role
                        row[f"alpha_{tag}"] = sol["alpha"]
                    rows.append(row)
                del pr
                torch.cuda.empty_cache()
            print(ctx["name"], seed, rel, "shuf done", flush=True)
        out["shuf_rows"] = rows
        return out
    return pass2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--seeds", default="0+1+2")
    ap.add_argument("--outdir", default="/coc/flash10/ksingara3/compositionality-theory/experiments/results/e53/e43_shuf")
    ap.add_argument("--src", default="/coc/flash10/ksingara3/compositionality-theory/experiments/results/e43")
    a = ap.parse_args()
    E.ALPHAS = np.logspace(-3, 9, 25)
    os.makedirs(a.outdir, exist_ok=True)
    for name in a.models.split("+"):
        for seed in map(int, a.seeds.split("+")):
            tag = f"{name.replace('/', '_')}_s{seed}"
            fn = os.path.join(a.outdir, tag + ".json")
            if os.path.exists(fn):
                continue
            ref = json.load(open(os.path.join(a.src, tag + ".json"), encoding="utf-8"))
            sels = {"whole": (ref["sel_whole"][0], ref["sel_whole"][1]), "period": (ref["sel_period"][0], ref["sel_period"][1])}
            layers = sorted({v[0] for v in sels.values()})
            r = F.run(name, seed, "cuda", None, layers=layers, sel_whole=tuple(ref["sel_whole"]), pass2=pass2_factory(sels), do_edits=False)
            gc.collect(); torch.cuda.empty_cache()  # F.run leaves reference cycles that keep the previous model on the GPU
            with open(fn + ".tmp", "w", encoding="utf-8") as f:
                json.dump(r, f)
            os.replace(fn + ".tmp", fn)
