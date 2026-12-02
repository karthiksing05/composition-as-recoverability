"""E49: learned interchange interventions (distributed alignment search) on pre-question states
(notes/audit/PLAN_R10.md, section E49).  Reuses e43_falsifier (sentences, nouns, splits, prompt, hooks, token positions,
selected layer through the run() hooks), as e43b_sweep does.

Causal variable: which mentioned noun is the figure (first or second), carried at all sentence tokens before the question.
Base: sentence "a f R a g" (or the converse phrasing) with f the figure.  Source: the OTHER phrasing with the same nouns in
the same order of mention, so the source differs from the base only in which mentioned noun is the figure
(canonical base "a f on a g" / converse source "a f under a g"; the reverse for the other direction).
Intervention at hidden layer li, every sentence token (first sentence token .. period): h <- h + (s - h) Q Q^T, Q (D, d)
orthonormal columns = the first d dimensions of a learned rotation (only the span matters for a swap of the first d rotated
coordinates, so the rotation is parametrised by its first d columns through QR).
Success: figure question answers g and ground question answers f (both from the same cache, one forward pass each with the
same edit); answers = argmax of the first-token logits among {f, g}.
Fit on fitting nouns (cross entropy toward the switched answers, Adam, best epoch by validation nouns), test on fresh nouns.
Controls: random orthonormal subspace of the same d; no edit; full replacement of the sentence states by the source's.
Filter (matched token counts): base and source must have the same number of sentence tokens; f and g need distinct first tokens.
"""
import argparse, json, os, time
import numpy as np
import torch
import e4_pretrained as E
from e9_behavior import QUESTIONS, fmt
from e11_tokens import spans
from e21_intervene import locate
import e43_falsifier as F

DS = (1, 4, 16)


def sel_layer(name, seed, e43dir, e43bdir):
    fn = os.path.join(e43dir, f"{name.replace('/', '_')}_s{seed}.json")
    if not os.path.exists(fn):
        fn = os.path.join(e43bdir, f"b_{name.replace('/', '_')}_s{seed}.json")
    e = json.load(open(fn, encoding="utf-8"))
    return int(e["sel_whole"][0]), e["sel_whole"][1], e["nlayers"], fn


def layer_set(li_sel, L):
    tags = {}
    for tag, li in (("sel", li_sel), ("q1", round(L / 4)), ("q2", round(L / 2)), ("q3", round(3 * L / 4))):
        tags.setdefault(int(li), []).append(tag)
    return tags  # layer -> tags


PSETS = ("P1", "P2", "P3", "P4")


def pick_pos(P, pset):
    if pset == "P1":
        return list(P["sent"])
    if pset == "P2":
        return sorted(set(P["n1"]) | set(P["n2"]) | {P["per"]})
    if pset == "P3":
        return [P["per"]]
    return sorted(set(P["n1"]) | set(P["n2"]))


def make_items(ctx, st, rel, pairs, dr, pset):
    """Items for one relation and direction dr (0: base canonical, 1: base converse).  Returns (items, drops)."""
    tok, first_tok = ctx["tok"], ctx["first_tok"]
    head = st["head"]
    tb, ts = (st["canon"], st["conv"]) if dr == 0 else (st["conv"], st["canon"])
    s0 = len(head) + len("Sentence: ")
    items, nd = [], dict(total=0, first_token=0, token_count=0)
    for (f, g) in pairs:
        nd["total"] += 1
        if first_tok(f) == first_tok(g):
            nd["first_token"] += 1; continue
        sb, ss = tb.format(x=f, y=g), ts.format(x=g, y=f)  # same order of mention, figure differs
        pb = [head + fmt(sb, q) for q in QUESTIONS[rel]]
        ps = head + fmt(ss, QUESTIONS[rel][0])
        ob = tok(pb[0], return_offsets_mapping=True)["offset_mapping"]
        os_ = tok(ps, return_offsets_mapping=True)["offset_mapping"]
        a, b = spans(tb, f, g)
        PB = F.positions(ob, s0, s0 + len(sb), (s0 + a[0], s0 + a[1]), (s0 + b[0], s0 + b[1]))
        a2, b2 = spans(ts, g, f)
        PS = F.positions(os_, s0, s0 + len(ss), (s0 + a2[0], s0 + a2[1]), (s0 + b2[0], s0 + b2[1]))
        pb_, ps_ = pick_pos(PB, pset), pick_pos(PS, pset)
        if len(PB["sent"]) != len(PS["sent"]) or pb_ != ps_:
            nd["token_count"] += 1; continue
        items.append(dict(rel=rel, f=f, g=g, pb=pb, ps=ps, pos=pb_, cand=[first_tok(f), first_tok(g)]))
    nd["kept"] = len(items)
    return items, nd


@torch.no_grad()
def capture_src(tok, mod, dev, items, li, bs=16):
    blocks, _ = locate(mod)
    emb = mod.get_input_embeddings()
    mod_ = emb if li == 0 else blocks[li - 1]
    for s in range(0, len(items), bs):
        it = items[s:s + bs]
        enc = tok([x["ps"] for x in it], padding=True, return_tensors="pt").to(dev)
        buf = {}

        def hook(_m, _i, o):
            t = o[0] if isinstance(o, tuple) else o
            buf["h"] = t.detach()
        h = mod_.register_forward_hook(hook)
        try:
            mod.base_model(**enc)
        finally:
            h.remove()
        for b, x in enumerate(it):
            x.setdefault("src", {})[li] = buf["h"][b, x["pos"]].cpu()


def logits2(tok, mod, dev, items, li, Q, grad=False):
    """Two-way logits (B, 2) for the figure question and the ground question; Q None = no edit, "full" = replace states."""
    blocks, _ = locate(mod)
    emb = mod.get_input_embeddings()
    mod_ = emb if li == 0 else blocks[li - 1]
    B = len(items)
    prompts = [x["pb"][0] for x in items] + [x["pb"][1] for x in items]
    enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
    last = enc["attention_mask"].sum(1) - 1
    if Q is not None:
        srcs = [x["src"][li].to(dev) for x in items] * 2
        poss = [x["pos"] for x in items] * 2

    def hook(_m, _i, o):
        t = o[0] if isinstance(o, tuple) else o
        t = t.clone()
        for b in range(2 * B):
            h = t[b, poss[b]]
            if isinstance(Q, str):
                new = srcs[b]
            else:
                d_ = (srcs[b].float() - h.float()) @ Q @ Q.T
                new = (h.float() + d_)
            t[b, poss[b]] = new.to(t.dtype)
        return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t
    hk = mod_.register_forward_hook(hook) if Q is not None else None
    ctxm = torch.enable_grad() if grad else torch.no_grad()
    try:
        with ctxm:
            hs = mod.base_model(**enc, use_cache=False).last_hidden_state
            hl = hs[torch.arange(2 * B, device=dev), last]
            lg = mod.get_output_embeddings()(hl).float()
    finally:
        if hk is not None:
            hk.remove()
    cand = torch.tensor([x["cand"] for x in items] * 2, device=dev)
    lg = torch.gather(lg, 1, cand)
    return lg[:B], lg[B:]


def evaluate(tok, mod, dev, items, li, Q, mb):
    fig, gnd = [], []
    for s in range(0, len(items), mb):
        a, b = logits2(tok, mod, dev, items[s:s + mb], li, Q)
        fig.append(a.argmax(1).cpu()); gnd.append(b.argmax(1).cpu())
    fig = torch.cat(fig).numpy(); gnd = torch.cat(gnd).numpy()
    return fig, gnd  # switched means fig == 1 (answers g) and gnd == 0 (answers f)


def summarize(items, fig, gnd, **kw):
    rels = np.array([x["rel"] for x in items])
    ok = (fig == 1) & (gnd == 0)
    r = dict(kw, n=len(items), base_ok=float(((fig == 0) & (gnd == 1)).mean()), acc=float(ok.mean()), fig_switch=float((fig == 1).mean()), gnd_switch=float((gnd == 0).mean()))
    r["by_rel"] = {rl: dict(n=int((rels == rl).sum()), acc=float(ok[rels == rl].mean())) for rl in sorted(set(rels))}
    return r


def orth(W):
    return torch.linalg.qr(W)[0]


def fit_das(tok, mod, dev, tr, va, li, d, D, seed, lr_rel, epochs, bs, mb):
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    W = (torch.randn(D, d, generator=g) / np.sqrt(D)).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([W], lr=lr_rel / np.sqrt(D))
    rng = np.random.default_rng(seed)
    best = (-1, None, None)
    hist = []
    for ep in range(epochs):
        order = rng.permutation(len(tr))
        for s in range(0, len(order), bs):
            batch = [tr[i] for i in order[s:s + bs]]
            opt.zero_grad()
            tot = 0.0
            for m in range(0, len(batch), mb):
                sub = batch[m:m + mb]
                Q = orth(W)
                lf, lg_ = logits2(tok, mod, dev, sub, li, Q, grad=True)
                loss = (torch.nn.functional.cross_entropy(lf, torch.ones(len(sub), dtype=torch.long, device=dev), reduction="sum")
                        + torch.nn.functional.cross_entropy(lg_, torch.zeros(len(sub), dtype=torch.long, device=dev), reduction="sum")) / (2 * len(batch))
                loss.backward(); tot += float(loss)
            opt.step()
        with torch.no_grad():
            Q = orth(W).detach()
        fg, gg = evaluate(tok, mod, dev, va, li, Q, mb)
        vacc = float(((fg == 1) & (gg == 0)).mean())
        hist.append((ep, tot, vacc))
        if vacc > best[0]:
            best = (vacc, Q.clone(), ep)
    return best[1], dict(val_acc=best[0], best_epoch=best[2], hist=hist)


def make_pass2(outfn, args):
    part = outfn + ".partial.json"

    def pass2(ctx):
        tok, mod, dev, store, out, L, seed, name = (ctx[k] for k in ("tok", "mod", "dev", "store", "out", "L", "seed", "name"))
        for p in mod.parameters():
            p.requires_grad_(False)
        D = mod.config.hidden_size
        tags = layer_set(int(ctx["sel_whole"][0]), L)
        out.update(layers={str(k): v for k, v in tags.items()}, rows=[], drops=[], fit_info=[])
        done = json.load(open(part, encoding="utf-8")) if os.path.exists(part) else dict(rows=[], blocks=[], drops=[], fit_info=[])
        rng = np.random.default_rng(seed + 4949)
        # pair lists per relation
        pairs = {}
        for rel, st in store.items():
            fa = [(st["fig"][i], st["gnd"][i]) for i in st["Fa"]]; va = [(st["fig"][i], st["gnd"][i]) for i in st["Va"]]
            fa = list(dict.fromkeys(fa)); va = list(dict.fromkeys(va))
            tr = [fa[i] for i in rng.permutation(len(fa))[:args.ntr]]
            vv = [va[i] for i in rng.permutation(len(va))[:args.nva]]
            te = list(st["fresh_pairs"][:args.nte])
            pairs[rel] = (tr, vv, te)
        t0 = time.time()
        only_l = [int(x) for x in args.only_layers.split(",")] if args.only_layers else None
        only_d = [int(x) for x in args.only_ds.split(",")] if args.only_ds else DS
        for pset, dr in [(p, q) for p in args.psets.split(",") for q in (0, 1)]:
            data = {"tr": [], "va": [], "te": []}
            nds = []
            for rel, st in store.items():
                for k, pl in zip(("tr", "va", "te"), pairs[rel]):
                    it, nd = make_items(ctx, st, rel, pl, dr, pset)
                    data[k] += it
                    nds.append(dict(rel=rel, split=k, direction=dr, pset=pset, **nd))
            if not any(r["direction"] == dr and r.get("pset") == pset for r in done["drops"]):
                done["drops"] += nds
            print(name, seed, pset, "direction", dr, {k: len(v) for k, v in data.items()}, flush=True)
            if min(len(v) for v in data.values()) == 0:
                continue
            for li, tg in sorted(tags.items()):
                if only_l and li not in only_l:
                    continue
                key = f"{pset}|{dr}|{li}"
                if key in done["blocks"]:
                    continue
                for k in data:
                    capture_src(tok, mod, dev, data[k], li)
                base = dict(model=name, seed=seed, layer=li, layer_tags=tg, pset=pset, direction=("canon->conv", "conv->canon")[dr])
                rows, infos = [], []
                fg, gg = evaluate(tok, mod, dev, data["te"], li, None, args.mb)
                rows.append(summarize(data["te"], fg, gg, kind="none", d=0, **base))
                fg, gg = evaluate(tok, mod, dev, data["te"], li, "full", args.mb)
                rows.append(summarize(data["te"], fg, gg, kind="full", d=D, **base))
                for d in only_d:
                    gR = torch.Generator(device="cpu"); gR.manual_seed(seed * 1000 + li * 10 + d)
                    Qr = orth(torch.randn(D, d, generator=gR).to(dev))
                    fg, gg = evaluate(tok, mod, dev, data["te"], li, Qr, args.mb)
                    rows.append(summarize(data["te"], fg, gg, kind="rand", d=d, **base))
                    Q, info = fit_das(tok, mod, dev, data["tr"], data["va"], li, d, D, seed * 100 + li + d, args.lr, args.epochs, args.bs, args.mb)
                    fg, gg = evaluate(tok, mod, dev, data["te"], li, Q, args.mb)
                    r = summarize(data["te"], fg, gg, kind="das", d=d, val_acc=info["val_acc"], best_epoch=info["best_epoch"], **base)
                    rows.append(r)
                    infos.append(dict(base, d=d, **info))
                    print(name, seed, key, "d", d, "das", round(r["acc"], 3), "rand", round(rows[-2]["acc"], 3), "val", round(info["val_acc"], 3),
                          "none", round(rows[0]["acc"], 3), "full", round(rows[1]["acc"], 3), f"{time.time() - t0:.0f}s", flush=True)
                    del Q
                    torch.cuda.empty_cache()
                for k in data:
                    for x in data[k]:
                        x["src"].pop(li, None)
                done["rows"] += rows; done["fit_info"] += infos; done["blocks"].append(key)
                with open(part + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(done, f)
                os.replace(part + ".tmp", part)
        out["rows"], out["drops"], out["fit_info"] = done["rows"], done["drops"], done["fit_info"]
        out["args"] = vars(args)
        return out
    return pass2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outdir", default="results/e49")
    ap.add_argument("--e43dir", default="results/e43")
    ap.add_argument("--e43bdir", default="results/e43b")
    ap.add_argument("--ntr", type=int, default=80)
    ap.add_argument("--nva", type=int, default=30)
    ap.add_argument("--nte", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--mb", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.05, help="Adam lr = lr / sqrt(D)")
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--psets", default="P1,P2,P3,P4")
    ap.add_argument("--only_layers", default="")
    ap.add_argument("--only_ds", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    E.ALPHAS = np.logspace(-3, 9, 25)
    os.makedirs(a.outdir, exist_ok=True)
    fn = os.path.join(a.outdir, f"{a.model.replace('/', '_')}_s{a.seed}{a.tag}.json")
    if os.path.exists(fn):
        raise SystemExit("done")
    li_sel, cname, L, src = sel_layer(a.model, a.seed, a.e43dir, a.e43bdir)
    print("selected layer", li_sel, cname, "from", src, flush=True)
    layers = sorted(layer_set(li_sel, L))
    r = F.run(a.model, a.seed, "cuda", fn, a.small, layers=layers, sel_whole=(li_sel, cname), pass2=make_pass2(fn, a))
    r["e43_selected_from"] = src
    with open(fn + ".tmp", "w", encoding="utf-8") as f:
        json.dump(r, f)
    os.replace(fn + ".tmp", fn)
