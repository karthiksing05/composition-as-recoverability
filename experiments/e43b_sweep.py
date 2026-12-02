"""E43b (notes/audit/PLAN_R9.md, section E43b): follow-up to E43 (e43_falsifier.py, reused through its run() hooks).

mode a: probe-edit scale sweep.  Same items, nouns, donors, selected (layer, code) and u as E43 (pass 1 and the donor draws
        replay E43's random streams; the selected layer comes from the E43 JSON).  Edits alpha*u for alpha in {1,10,30,100}
        at the E43 selected layer ("sel") and at the layer two thirds through the network ("two_thirds" = round(2L/3)), added
        to every sentence token as in E43, plus 3 random directions with the same norm per item (kind "rand", draw d).
mode b: E43 part (a) only (whole + period probes, all layers) on gpt2-large / pythia-1.4b, plus the unedited answers on the
        same triple items as E43 (candidates A, B, C), both phrasings.
usage: python e43b_sweep.py --model M --seed S --mode a|b --outdir DIR [--small]
Resumable: finished (relation, phrasing) blocks are kept in <out>.partial.json.
"""
import argparse, json, os, time
import numpy as np
import torch
import e4_pretrained as E
from e9_behavior import QUESTIONS, fmt
from e11_tokens import spans
import e43_falsifier as F

ALPHAS_E = (1, 10, 30, 100)
NDRAW = 3


def trips_for(ctx, st, tm, rng2):
    """Same donor draws and filtering as E43 pass 2 (the rng2 stream must be consumed for every pair)."""
    trip, nd = [], dict(total=0, token_count=0, first_token=0)
    ntok, first_tok, fr_n = ctx["ntok"], ctx["first_tok"], ctx["fr_n"]
    for (x, y) in st["fresh_pairs"][:F.NT]:
        C = fr_n[rng2.integers(len(fr_n))]
        nd["total"] += 1
        if C in (x, y) or not (ntok[x] == ntok[y] == ntok[C]):
            nd["token_count"] += 1; continue
        if len({first_tok(x), first_tok(y), first_tok(C)}) < 3:
            nd["first_token"] += 1; continue
        trip.append((x, y, C))
    return trip, nd


def summarize(Fa_, Ga_, base, **kw):
    f = np.concatenate(Fa_).argmax(1); g = np.concatenate(Ga_).argmax(1)  # 0=A 1=B 2=C
    return dict(base, **kw, n=len(f), fig_A=float((f == 0).mean()), fig_B=float((f == 1).mean()), fig_C=float((f == 2).mean()),
                gnd_A=float((g == 0).mean()), gnd_B=float((g == 1).mean()), gnd_C=float((g == 2).mean()),
                both_correct=float(((f == 0) & (g == 1)).mean()), fig_C_and_gnd_B=float(((f == 2) & (g == 1)).mean()))


def make_pass2(mode, outfn):
    part = outfn + ".partial.json"

    def pass2(ctx):
        tok, mod, dev, store, Tcodes, idx, out, L = (ctx[k] for k in ("tok", "mod", "dev", "store", "Tcodes", "idx", "out", "L"))
        seed, small, name = ctx["seed"], ctx["small"], ctx["name"]
        li_sel, cname = ctx["sel_whole"]
        lay = {"sel": li_sel, "two_thirds": int(round(2 * L / 3))}
        out.update(layers=lay, mode=mode, rows=[], drops=[])
        done = json.load(open(part, encoding="utf-8")) if os.path.exists(part) else dict(rows=[], blocks=[], drops=[])
        rng2 = np.random.default_rng(seed + 777)
        gen = torch.Generator(device=dev); gen.manual_seed(seed * 7919 + 1)
        t0 = time.time()
        for rel, st in store.items():
            head = st["head"]
            Wp = None
            for phi, tm in enumerate((st["canon"], st["conv"])):
                trip, nd = trips_for(ctx, st, tm, rng2)
                key = f"{rel}|{phi}"
                if key in done["blocks"]:
                    continue
                if small:
                    trip = trip[:48]
                if not trip:
                    continue
                if mode == "a" and Wp is None:
                    Wp = {}
                    for tag, li in lay.items():
                        T = Tcodes[(cname, li)]
                        Xs = st["H"][("whole", li)]
                        pr = F.Probe(Xs, st["Fa"], st["Va"], dev)
                        sol = pr.solve(T[[idx[st["fig"][i]] for i in st["Fa"]]], T[[idx[st["fig"][i]] for i in st["Va"]]])
                        D = Xs.shape[1] // 4
                        Wp[tag] = torch.linalg.pinv(sol["W"].reshape(4, D, -1).sum(0))
                        del pr
                        torch.cuda.empty_cache()
                s0 = len(head) + len("Sentence: ")
                res = {}
                for b0 in range(0, len(trip), 12):
                    tb = trip[b0:b0 + 12]; B = len(tb)
                    sent = [tm.format(x=x, y=y) for x, y, _ in tb]
                    pf = [head + fmt(t, QUESTIONS[rel][0]) for t in sent]
                    pg = [head + fmt(t, QUESTIONS[rel][1]) for t in sent]
                    sp_ = [spans(tm, x, y) for x, y, _ in tb]
                    offs = [tok(p, return_offsets_mapping=True)["offset_mapping"] for p in pf]
                    POS = [F.positions(o, s0, s0 + len(t), (s0 + a[0], s0 + a[1]), (s0 + b[0], s0 + b[1])) for o, t, (a, b) in zip(offs, sent, sp_)]
                    cand = np.array([[ctx["first_tok"](x), ctx["first_tok"](y), ctx["first_tok"](C)] for x, y, C in tb])
                    res.setdefault(("none",), []).append((F.run_batch(tok, mod, pf, dev, cand), F.run_batch(tok, mod, pg, dev, cand)))
                    if mode != "a":
                        continue
                    for tag, li in lay.items():
                        T = Tcodes[(cname, li)]
                        dc = np.stack([T[idx[C]] - T[idx[x]] for x, _, C in tb])
                        u = torch.tensor(dc, device=dev, dtype=torch.float32) @ Wp[tag]  # (B, D), identical to E43's u
                        un = u.norm(dim=1)
                        res.setdefault(("unorm", tag), []).append(un.cpu().numpy())
                        for al in ALPHAS_E:
                            dirs = [("edit", 0, al * u)]
                            for d in range(NDRAW):
                                r = torch.randn(u.shape, device=dev, generator=gen)
                                dirs.append(("rand", d, r / r.norm(dim=1, keepdim=True) * (al * un)[:, None]))
                            for kind, d, vec in dirs:
                                add = [(P["sent"], vec[b]) for b, P in enumerate(POS)]
                                ef = F.run_batch(tok, mod, pf, dev, cand, add=add, li_add=li)
                                eg = F.run_batch(tok, mod, pg, dev, cand, add=add, li_add=li)
                                res.setdefault((kind, tag, al, d), []).append((ef, eg))
                base = dict(model=name, seed=seed, rel=rel, phrasing=("canonical", "converse")[phi], code=cname)
                rows = []
                for k, v in res.items():
                    if k[0] == "unorm":
                        continue
                    if k[0] == "none":
                        rows.append(summarize([a for a, _ in v], [b for _, b in v], base, kind="none", layer_tag="-", layer=-1, alpha=0, draw=0))
                    else:
                        kind, tag, al, d = k
                        r = summarize([a for a, _ in v], [b for _, b in v], base, kind=kind, layer_tag=tag, layer=lay[tag], alpha=al, draw=d)
                        r["u_norm"] = float(np.concatenate(res[("unorm", tag)]).mean())
                        rows.append(r)
                done["rows"] += rows; done["blocks"].append(key); done["drops"].append(dict(rel=rel, phrasing=phi, **nd, kept=len(trip)))
                with open(part + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(done, f)
                os.replace(part + ".tmp", part)
                print(name, seed, rel, ("can", "con")[phi], "n", len(trip), f"{time.time() - t0:.0f}s", flush=True)
        out["rows"], out["drops"] = done["rows"], done["drops"]
        return out
    return pass2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mode", choices=["a", "b"], required=True)
    ap.add_argument("--outdir", default="results/e43b")
    ap.add_argument("--e43dir", default="results/e43")
    ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    E.ALPHAS = np.logspace(-3, 9, 25)
    os.makedirs(a.outdir, exist_ok=True)
    fn = os.path.join(a.outdir, f"{a.mode}_{a.model.replace('/', '_')}_s{a.seed}.json")
    if os.path.exists(fn):
        raise SystemExit("done")
    kw = dict(pass2=make_pass2(a.mode, fn))
    if a.mode == "a":
        e = json.load(open(os.path.join(a.e43dir, f"{a.model.replace('/', '_')}_s{a.seed}.json"), encoding="utf-8"))
        L = e["nlayers"]
        kw.update(layers=sorted({int(e["sel_whole"][0]), int(round(2 * L / 3))}), sel_whole=tuple(e["sel_whole"]))
    else:
        kw.update(do_edits=False)
    r = F.run(a.model, a.seed, "cuda", fn, a.small, **kw)
    with open(fn + ".tmp", "w", encoding="utf-8") as f:
        json.dump(r, f)
    os.replace(fn + ".tmp", fn)
