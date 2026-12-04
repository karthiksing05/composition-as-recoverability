"""E43: the falsifier on language models (notes/audit/PLAN_R9.md, section E43).

Pipeline of E33/E11/E21: same nouns and splits (seed -> shuffle, 165 fit / 40 val / 100 fresh), 4-demonstration prompt,
five relations (canonical/converse), whitened 16-PC part codes of "a x" / "there is a x here", ridge with the penalty chosen on
validation nouns, layer x code chosen on validation nouns.  Roles are by meaning: figure = x.

Whole = every token state of the sentence before any question, here the concatenation of four token states of the prompt's
sentence: last token of the first-mentioned noun, of the second-mentioned noun, of the relation words (the connective before
the final article), and the period.  Causality: none of these states sees the question.

(a) Linear probe of the whole (both phrasings of fitting nouns, targets figure code and ground code), scored on fresh nouns:
    kappa from the references of E11 (ref_pos = concat in order of mention, ref_sem = concat in semantic order, ref_sum = sum
    of the same part codes; floor ref_sum), role accuracy (chance 0.5), canonical and converse separately.  Same probe on the
    period state alone.  Pythia step0 control (part (a) only).
(b) One-role edits, same fixed operation for every sentence, on fresh pairs (A figure, B ground) with a fresh donor C:
      slot1   patch all token states (embedding + every block output) of the first-mentioned noun with those of the same
              sentence carrying C in that slot
      probe   add u = (sum_k W_fig,k)^+ (c_C - c_A) to every sentence token at the selected layer (u moves the probe's reading
              of the four read positions by c_C - c_A; W_fig,k = k-th D-block of the whole probe's figure weights)
      oracle  patch the slot that holds the figure (meaning) with the sentence carrying C there
    Items keep only triples whose A, B, C have equal token counts and distinct first tokens (drops logged).
    Figure and ground questions both asked from the same edited cache (the sentence prefix is identical for both questions; a
    forward pass with the same edit per question).  Answers = argmax of the first-token logits among {A, B, C}.
(c) Unedited accuracy on both questions, and both right on the same cache.
"""
import argparse, json, os, time
import numpy as np
import torch
import e4_pretrained as E
from e7_roles import PAIRS
from e9_behavior import QUESTIONS, item, fmt, N_DEMO
from e11_tokens import spans, tok_at
from e33_lm_controls import embed_bare, layer_list, ALPHAS
from e21_intervene import locate

NT = 300  # test pairs per relation (before drops)


def _aligned(tok, head, tm, rel, x, y, C):
    """E62 deviation: the E43 assertion on source/target token alignment, applied as a per-triple filter (same checks, same
    spans / positions as the edit loop below) so that a sentencepiece tokenisation quirk drops the triple instead of aborting the run."""
    s0 = len(head) + len("Sentence: ")
    slot1_is_x = tm[tm.index("{") + 1] == "x"
    sent = tm.format(x=x, y=y)
    offs = tok(head + fmt(sent, QUESTIONS[rel][0]), return_offsets_mapping=True)["offset_mapping"]
    a, b = spans(tm, x, y)
    P0 = positions(offs, s0, s0 + len(sent), (s0 + a[0], s0 + a[1]), (s0 + b[0], s0 + b[1]))
    figslot = P0["n1"] if slot1_is_x else P0["n2"]
    for en in ("slot1", "oracle"):
        srcn = (C, y) if en == "oracle" or slot1_is_x else (x, C)
        if en == "slot1":
            srcn = (C, y) if slot1_is_x else (x, C)
        src = tm.format(x=srcn[0], y=srcn[1])
        so = tok(head + fmt(src, QUESTIONS[rel][0]), return_offsets_mapping=True)["offset_mapping"]
        a_, b_ = spans(tm, *srcn)
        pp = positions(so, s0, s0 + len(src), (s0 + a_[0], s0 + a_[1]), (s0 + b_[0], s0 + b_[1]))
        sp = pp["n1"] if (en == "slot1" or slot1_is_x) else pp["n2"]
        tgt = P0["n1"] if en == "slot1" else figslot
        if not (len(sp) == len(tgt) and len(so) == len(offs)):
            return False
    return True


# ---------------------------------------------------------------- model
def load_lm(name, dev):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    repo, _, rev = name.partition("@")
    kw = dict(revision=rev) if rev else {}
    tok = AutoTokenizer.from_pretrained(repo, **kw)
    mod = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, **kw).to(dev).eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok, mod


def positions(offs, sent0, pchar, n1, n2):
    """Token positions of the noun spans (all overlapping tokens), relation last token, period."""
    ov = lambda s, e: [k for k, (a, b) in enumerate(offs) if b > s and a < e and b > a]
    rel_end = n2[0] - 3  # the gap ends in " a ": last character of the relation words is n2[0] - 4
    return dict(n1=ov(*n1), n2=ov(*n2), rel=tok_at(offs, rel_end), per=tok_at(offs, pchar + 1),
                sent=[k for k, (a, b) in enumerate(offs) if b > sent0 and a <= pchar and b > a])


@torch.no_grad()
def extract(tok, mod, prompts, meta_pos, layers, dev, bs=32):
    """meta_pos[i] = (sent0, pchar, n1 span, n2 span) in prompt characters.  Returns dict (feat, li) -> bf16 (N, d):
    whole = [n1 last, n2 last, rel last, period], period = period state."""
    out = {}
    for s in range(0, len(prompts), bs):
        b = tok(prompts[s:s + bs], padding=True, return_tensors="pt", return_offsets_mapping=True)
        offs = b.pop("offset_mapping").tolist()
        b = b.to(dev)
        hs = mod.base_model(**b, output_hidden_states=True).hidden_states
        P = [positions(o, *mp) for o, mp in zip(offs, meta_pos[s:s + bs])]
        ar = torch.arange(len(P), device=dev)
        ix = {k: torch.tensor([p[k][-1] if isinstance(p[k], list) else p[k] for p in P], device=dev) for k in ("n1", "n2", "rel", "per")}
        for li in layers:
            h = hs[li]
            out.setdefault(("whole", li), []).append(torch.cat([h[ar, ix[k]] for k in ("n1", "n2", "rel", "per")], 1).cpu())
            out.setdefault(("period", li), []).append(h[ar, ix["per"]].cpu())
    return {k: torch.cat(v) for k, v in out.items()}


# ---------------------------------------------------------------- ridge
def r2(p, t):
    return float(1 - ((p - t) ** 2).sum() / ((t - t.mean(0)) ** 2).sum())


class Probe:
    """Ridge from rows F (centred) with the penalty chosen on rows V (new nouns); SVD shared by every target."""

    def __init__(self, X, F, V, dev):
        self.dev = dev
        Xf = X[F].to(dev).float()
        self.mu = Xf.mean(0)
        self.U, self.s, self.Vt = torch.linalg.svd(Xf - self.mu, full_matrices=False)
        self.Zv = (X[V].to(dev).float() - self.mu) @ self.Vt.T
        del Xf

    def solve(self, Tf, Tv):
        Tf = torch.tensor(Tf, device=self.dev, dtype=torch.float32); Tv = torch.tensor(Tv, device=self.dev, dtype=torch.float32)
        ym = Tf.mean(0); UtY = self.U.T @ (Tf - ym)
        best = None
        for a in ALPHAS:
            Wp = (self.s / (self.s ** 2 + a))[:, None] * UtY
            sc = r2(self.Zv @ Wp + ym, Tv)
            if best is None or sc > best[0]:
                best = (sc, a, Wp)
        sc, a, Wp = best
        return dict(val=sc, alpha=float(a), ym=ym, W=self.Vt.T @ Wp)

    def predict(self, X, R, sol, bs=1000):
        out = []
        for i in range(0, len(R), bs):
            out.append((X[R[i:i + bs]].to(self.dev).float() - self.mu) @ sol["W"] + sol["ym"])
        return torch.cat(out)


def score(p, tg, ot):
    tg = torch.tensor(tg, device=p.device, dtype=torch.float32); ot = torch.tensor(ot, device=p.device, dtype=torch.float32)
    return r2(p, tg), float((((p - tg) ** 2).sum(1) < ((p - ot) ** 2).sum(1)).float().mean())


# ---------------------------------------------------------------- patching
@torch.no_grad()
def run_batch(tok, mod, prompts, dev, cand, capture=None, patch=None, add=None, li_add=None):
    """capture: list of position lists -> returns per prompt tensor (L+1, n_pos, D) of embedding + block outputs.
    patch: list of (positions, tensor (L+1, n_pos, D)) or None.  add: list of (positions, vec (D,)) or None, added to the
    output of hidden layer li_add.  cand: (B, 3) first-token ids.  Returns logits (B, 3) at the last real token."""
    blocks, _ = locate(mod)
    emb = mod.get_input_embeddings()
    enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
    last = enc["attention_mask"].sum(1) - 1
    B = len(prompts)
    cap = [[None] * (len(blocks) + 1) for _ in range(B)] if capture is not None else None
    hooks = []

    def mk(l):
        def hook(_m, _i, o):
            t = o[0] if isinstance(o, tuple) else o
            if capture is not None:
                for b in range(B):
                    cap[b][l] = t[b, capture[b]].detach().clone()
            if patch is not None:
                t = t.clone()
                for b in range(B):
                    if patch[b] is not None:
                        t[b, patch[b][0]] = patch[b][1][l].to(t.dtype)
            if add is not None and l == li_add:
                t = t.clone() if patch is None else t
                for b in range(B):
                    if add[b] is not None:
                        t[b, add[b][0]] = t[b, add[b][0]] + add[b][1].to(t.dtype)
            if patch is None and not (add is not None and l == li_add):
                return None
            return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t
        return hook
    hooks.append(emb.register_forward_hook(mk(0)))
    for l, blk in enumerate(blocks):
        hooks.append(blk.register_forward_hook(mk(l + 1)))
    try:
        lg = mod(**enc).logits
    finally:
        for h in hooks:
            h.remove()
    ix = torch.arange(B, device=dev)
    lg = lg[ix, last].float()
    res = torch.gather(lg, 1, torch.tensor(cand, device=dev))
    if capture is not None:
        return res.cpu().numpy(), [torch.stack(c) for c in cap]
    return res.cpu().numpy()


def run(name, seed, dev, outfn, small=False, layers=None, sel_whole=None, pass2=None, do_edits=None):
    """E43b hooks (defaults reproduce E43): layers overrides the layer list, sel_whole fixes the selected (layer, code),
    pass2(ctx) replaces the E43 edit pass and returns the output dict, do_edits=False stops after the probes."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    nouns = list(dict.fromkeys(E.NOUNS)); rng.shuffle(nouns)
    fit_n, val_n, fr_n = nouns[:E.N_FIT], nouns[E.N_FIT:E.N_FIT + E.N_VAL], nouns[E.N_FIT + E.N_VAL:E.N_FIT + E.N_VAL + E.N_FRESH]
    tok, mod = load_lm(name, dev)
    L = mod.config.num_hidden_layers
    layers = layers or layer_list(L)
    do_edits = ("pythia" not in name) if do_edits is None else do_edits
    codes_raw = {"phrase": embed_bare(tok, mod, [f"a {x}" for x in nouns], layers, dev),
                 "carrier": embed_bare(tok, mod, [f"there is a {x} here" for x in nouns], layers, dev)}
    idx = {x: i for i, x in enumerate(nouns)}
    pca = list(range(E.N_FIT))
    Tcodes = {}
    for cname, d in codes_raw.items():
        for li in layers:
            P = d[("mean", li)]
            pmu = P[pca].mean(0)
            _, sv, Vt = np.linalg.svd(P[pca] - pmu, full_matrices=False)
            Tcodes[(cname, li)] = (P - pmu) @ Vt[:E.K_PCA].T / (sv[:E.K_PCA] / np.sqrt(len(pca)))
    first_tok = lambda x: tok(" " + x, add_special_tokens=False)["input_ids"][0]
    ntok = {x: len(tok(" " + x, add_special_tokens=False)["input_ids"]) for x in nouns}
    nfit, nval, nfr = (3000, 600, 1000) if not small else (300, 100, 100)
    prob_rows, store = [], {}
    # ------------------------------------------------ pass 1: probes at every layer, all relations
    for rel, (canon, conv) in PAIRS.items():
        def sample(ns, k):
            prs = [(x, y) for x in ns for y in ns if x != y]
            return [prs[i] for i in rng.choice(len(prs), min(k, len(prs)), replace=False)]
        fitp, valp, frp = sample(fit_n, 3000), sample(val_n, 600), sample(fr_n, 1000)
        dn = rng.choice(fit_n, 2 * N_DEMO, replace=False)
        demo = [fmt(*item(rel, dn[2 * k], dn[2 * k + 1], p, q)[:2]) + f" {item(rel, dn[2 * k], dn[2 * k + 1], p, q)[2]}\n\n"
                for k, (p, q) in enumerate([(p, q) for p in (0, 1) for q in (0, 1)])]
        head = "Read each sentence and answer the question with one object.\n\n" + "".join(demo[i] for i in rng.permutation(len(demo)))
        fitp, valp, frp = fitp[:nfit], valp[:nval], frp[:nfr]
        texts, meta, tmpls = [], [], []
        for split, prs in (("fit", fitp), ("val", valp), ("fresh", frp)):
            for i, (x, y) in enumerate(prs):
                ph = i % 2
                tm = canon if ph == 0 else conv
                texts.append(tm.format(x=x, y=y)); meta.append((split, ph, x, y)); tmpls.append(tm)
        s0 = len(head) + len("Sentence: ")
        mpos = []
        for t, tm, (_, _, x, y) in zip(texts, tmpls, meta):
            a, b = spans(tm, x, y)
            mpos.append((s0, s0 + len(t), (s0 + a[0], s0 + a[1]), (s0 + b[0], s0 + b[1])))
        prompts = [head + fmt(t, QUESTIONS[rel][0]) for t in texts]
        assert all(p[m[1]] == "." for p, m in zip(prompts, mpos))
        H = extract(tok, mod, prompts, mpos, layers, dev)
        sp = np.array([m[0] for m in meta]); ph = np.array([m[1] for m in meta])
        fig = [m[2] for m in meta]; gnd = [m[3] for m in meta]
        first = [f if p == 0 else g for f, g, p in zip(fig, gnd, ph)]
        second = [g if p == 0 else f for f, g, p in zip(fig, gnd, ph)]
        sel = lambda *c: np.where(np.logical_and.reduce(c))[0]
        Fa, Va, Rc, Rv = sel(sp == "fit"), sel(sp == "val"), sel(sp == "fresh", ph == 0), sel(sp == "fresh", ph == 1)
        store[rel] = dict(head=head, fresh_pairs=frp, H=H, Fa=Fa, Va=Va, canon=canon, conv=conv, fig=fig, gnd=gnd, ph=ph, first=first, second=second)
        def fit_system(sname, Xs, cname, li):
            T = Tcodes[(cname, li)]
            Tt = {"fig": T[[idx[x] for x in fig]], "gnd": T[[idx[x] for x in gnd]]}
            pr = Probe(Xs, Fa, Va, dev)
            return pr, Tt

        def record(pr, Xs, Tt, sname, cname, li):
            for tn, (tg, ot) in (("fig", ("fig", "gnd")), ("gnd", ("gnd", "fig"))):
                sol = pr.solve(Tt[tg][Fa], Tt[tg][Va])
                row = dict(model=name, seed=seed, rel=rel, layer=li, nlayers=L, code=cname, system=sname, target=tn,
                           val_rec=sol["val"], alpha=sol["alpha"], dim=int(Xs.shape[1]))
                for k, R in (("can", Rc), ("conv", Rv)):
                    row[f"rec_{k}"], row[f"role_{k}"] = score(pr.predict(Xs, R, sol), Tt[tg][R], Tt[ot][R])
                prob_rows.append(row)
        for li in layers:
            for fs in ("whole", "period"):  # one SVD per state, both codes
                Xs = H[(fs, li)]
                pr = Probe(Xs, Fa, Va, dev)
                for cname in ("phrase", "carrier"):
                    T = Tcodes[(cname, li)]
                    record(pr, Xs, {"fig": T[[idx[x] for x in fig]], "gnd": T[[idx[x] for x in gnd]]}, fs, cname, li)
                del pr
            for cname in ("phrase", "carrier"):
                T = Tcodes[(cname, li)]
                Tt = {"fig": T[[idx[x] for x in fig]], "gnd": T[[idx[x] for x in gnd]]}
                Praw = codes_raw[cname][("mean", li)]
                A = Praw[[idx[x] for x in first]]; Bq = Praw[[idx[x] for x in second]]
                Fg = Praw[[idx[x] for x in fig]]; Gd = Praw[[idx[x] for x in gnd]]
                for sname, Xs in (("ref_pos", np.c_[A, Bq]), ("ref_sem", np.c_[Fg, Gd]), ("ref_sum", A + Bq)):
                    Xs = torch.tensor(Xs, dtype=torch.float32)
                    pr = Probe(Xs, Fa, Va, dev)
                    record(pr, Xs, Tt, sname, cname, li)
                    del pr
            torch.cuda.empty_cache()
        show = {f"{r['system']}-{r['target']}": round(r["role_conv"], 2) for r in prob_rows if r["rel"] == rel and r["layer"] == layers[-3 if len(layers) >= 3 else 0] and r["code"] == "phrase"}
        print(name, seed, rel, "layer", layers[-3 if len(layers) >= 3 else 0], show, f"{time.time() - t0:.0f}s", flush=True)
    # ------------------------------------------------ selection on validation nouns (whole probe, layers below the last)
    def pick(fs, allow_last):
        sc = {}
        for r in prob_rows:
            if r["system"] == fs and (allow_last or r["layer"] < L):
                sc.setdefault((r["layer"], r["code"]), []).append(r["val_rec"])
        return max(sc, key=lambda k: np.mean(sc[k]))
    sel_whole, sel_period = sel_whole or pick("whole", False), pick("period", True)
    print("selected whole", sel_whole, "period", sel_period, flush=True)
    out = dict(model=name, seed=seed, sel_whole=list(sel_whole), sel_period=list(sel_period), nlayers=L, probe_rows=prob_rows, edit_rows=[], unedited=[], drops=[])
    if pass2 is not None:
        return pass2(dict(tok=tok, mod=mod, dev=dev, store=store, Tcodes=Tcodes, idx=idx, fr_n=fr_n, ntok=ntok, first_tok=first_tok, sel_whole=sel_whole, out=out, small=small, L=L, seed=seed, name=name))
    if not do_edits:
        return out
    # ------------------------------------------------ pass 2: edits at the selected layer
    li_sel, cname = sel_whole
    rng2 = np.random.default_rng(seed + 777)
    for rel, st in store.items():
        T = Tcodes[(cname, li_sel)]
        Xs = st["H"][("whole", li_sel)]
        pr = Probe(Xs, st["Fa"], st["Va"], dev)
        sol = pr.solve(T[[idx[x] for x in [st["fig"][i] for i in st["Fa"]]]], T[[idx[x] for x in [st["fig"][i] for i in st["Va"]]]])
        D = Xs.shape[1] // 4
        Ws = sol["W"].reshape(4, D, -1).sum(0)  # (D, K)
        Wpinv = torch.linalg.pinv(Ws)  # (K, D)
        del pr
        torch.cuda.empty_cache()
        head = st["head"]
        for phi, tm in enumerate((st["canon"], st["conv"])):
            trip, ndrop = [], dict(total=0, token_count=0, first_token=0)
            for (x, y) in st["fresh_pairs"][:NT]:
                C = fr_n[rng2.integers(len(fr_n))]
                ndrop["total"] += 1
                if C in (x, y):
                    ndrop["token_count"] += 1; continue
                if not (ntok[x] == ntok[y] == ntok[C]):
                    ndrop["token_count"] += 1; continue
                if len({first_tok(x), first_tok(y), first_tok(C)}) < 3:
                    ndrop["first_token"] += 1; continue
                if not _aligned(tok, head, tm, rel, x, y, C):
                    ndrop["alignment"] = ndrop.get("alignment", 0) + 1; continue
                trip.append((x, y, C))
            out["drops"].append(dict(rel=rel, phrasing=phi, **ndrop, kept=len(trip)))
            if small:
                trip = trip[:48]
            s0 = len(head) + len("Sentence: ")
            i1 = tm.index("{")
            slot1_is_x = tm[i1 + 1] == "x"
            res = {k: [] for k in ("none", "slot1", "probe", "oracle")}
            for bs0 in range(0, len(trip), 12):
                tb = trip[bs0:bs0 + 12]
                B = len(tb)
                sent = [tm.format(x=x, y=y) for x, y, _ in tb]
                pf = [head + fmt(t, QUESTIONS[rel][0]) for t in sent]
                pg = [head + fmt(t, QUESTIONS[rel][1]) for t in sent]
                sp_ = [spans(tm, x, y) for x, y, _ in tb]
                offs = [tok(p, return_offsets_mapping=True)["offset_mapping"] for p in pf]
                POS = [positions(o, s0, s0 + len(t), (s0 + a[0], s0 + a[1]), (s0 + b[0], s0 + b[1])) for o, t, (a, b) in zip(offs, sent, sp_)]
                cand = np.array([[first_tok(x), first_tok(y), first_tok(C)] for x, y, C in tb])  # A, B, C
                figslot = lambda p: p["n1"] if slot1_is_x else p["n2"]
                edits = {"slot1": [p["n1"] for p in POS], "oracle": [figslot(p) for p in POS]}
                # source sentences: C in slot1 / C in the figure slot
                srcn = {"slot1": [(C, y) if slot1_is_x else (x, C) for x, y, C in tb], "oracle": [(C, y) for x, y, C in tb]}
                srcs = {k: [tm.format(x=a, y=b) for a, b in v] for k, v in srcn.items()}
                none_f = run_batch(tok, mod, pf, dev, cand); none_g = run_batch(tok, mod, pg, dev, cand)
                res["none"].append((none_f, none_g))
                for en in ("slot1", "oracle"):
                    ps = [head + fmt(t, QUESTIONS[rel][0]) for t in srcs[en]]
                    # source positions: same character spans in the source sentence (same token counts verified)
                    so = [tok(p, return_offsets_mapping=True)["offset_mapping"] for p in ps]
                    keep = []
                    spos = []
                    for b in range(B):
                        a_, b_ = spans(tm, *srcn[en][b])  # spans of the source sentence (its own noun lengths)
                        pp = positions(so[b], s0, s0 + len(srcs[en][b]), (s0 + a_[0], s0 + a_[1]), (s0 + b_[0], s0 + b_[1]))
                        spos.append(pp["n1"] if (en == "slot1" or slot1_is_x) else pp["n2"])
                    ok = [len(spos[b]) == len(edits[en][b]) and len(so[b]) == len(offs[b]) for b in range(B)]
                    assert all(ok), "token alignment of source and target differs (triples were filtered on token counts)"
                    _, capt = run_batch(tok, mod, ps, dev, cand, capture=spos)
                    patch = [(edits[en][b], capt[b]) for b in range(B)]
                    ef = run_batch(tok, mod, pf, dev, cand, patch=patch); eg = run_batch(tok, mod, pg, dev, cand, patch=patch)
                    res[en].append((ef, eg))
                # probe edit: u = pinv(sum W_k) (c_C - c_A) at every sentence token at layer li_sel
                dc = np.stack([T[idx[C]] - T[idx[x]] for x, _, C in tb])
                u = torch.tensor(dc, device=dev, dtype=torch.float32) @ Wpinv  # (B, D)
                add = [(P["sent"], u[b]) for b, P in enumerate(POS)]
                ef = run_batch(tok, mod, pf, dev, cand, add=add, li_add=li_sel); eg = run_batch(tok, mod, pg, dev, cand, add=add, li_add=li_sel)
                res["probe"].append((ef, eg))
                res.setdefault("unorm", []).append((u.norm(dim=1).cpu().numpy(), None))
            n = len(trip)
            if n == 0:
                continue
            for en in ("none", "slot1", "probe", "oracle"):
                F_ = np.concatenate([a for a, _ in res[en]]).argmax(1); G_ = np.concatenate([b for _, b in res[en]]).argmax(1)  # 0=A 1=B 2=C
                row = dict(model=name, seed=seed, rel=rel, phrasing=("canonical", "converse")[phi], edit=en, layer=li_sel, code=cname, n=n,
                           fig_A=float((F_ == 0).mean()), fig_B=float((F_ == 1).mean()), fig_C=float((F_ == 2).mean()),
                           gnd_A=float((G_ == 0).mean()), gnd_B=float((G_ == 1).mean()), gnd_C=float((G_ == 2).mean()),
                           both_correct=float(((F_ == 0) & (G_ == 1)).mean()), fig_C_and_gnd_B=float(((F_ == 2) & (G_ == 1)).mean()))
                if en == "probe":
                    row["u_norm"] = float(np.concatenate([a for a, _ in res["unorm"]]).mean())
                out["edit_rows"].append(row)
            r0 = [r for r in out["edit_rows"] if r["rel"] == rel and r["phrasing"] == ("canonical", "converse")[phi]]
            print(name, seed, rel, ("can", "con")[phi], "n", n, {r["edit"]: (round(r["fig_C"], 2), round(r["gnd_B"], 2)) for r in r0}, f"{time.time() - t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--outdir", default="results/e43")
    ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    E.ALPHAS = np.logspace(-3, 9, 25)
    dev = "cuda"
    os.makedirs(a.outdir, exist_ok=True)
    for name in a.models.split("+"):
        for seed in map(int, a.seeds.split("+")):
            fn = os.path.join(a.outdir, f"{name.replace('/', '_')}_s{seed}.json")
            if os.path.exists(fn):
                continue
            r = run(name, seed, dev, fn, a.small)
            with open(fn + ".tmp", "w", encoding="utf-8") as f:
                json.dump(r, f)
            os.replace(fn + ".tmp", fn)
