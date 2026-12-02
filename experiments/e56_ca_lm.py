"""E56: context-agnostic composition (CA) in 7B-class language models vs compositional task success
(notes/audit/PLAN_R12.md, section E56).  Reuses e43_falsifier.run() (nouns, splits, relations, prompt heads, 16 whitened PC part
codes, ridge probes at every E43 layer -> ridge kappa; validation selection of the whole-probe layer) and adds, in the pass2 hook:

 (1) task success on new (fresh) nouns, E43 protocol exactly (same pairs, same donor C via rng seed+777, same drop filter,
     argmax of first-token logits among {A figure, B ground, C donor}), unedited, canonical and converse, both role questions.
 (2) CA on the pre-question state at every 4th layer (plus the selected layer) for two position sets:
        P1 = all sentence tokens (zero-padded to the longest template; padded slots are 0 in every state so D = 0 there)
        P2 = noun spans (first-mentioned, second-mentioned) + period (E49 P2)
     Swaps x -> x' over fresh nouns; role r in {1 = figure, 2 = ground} by meaning; contexts c = (other noun z in Z) x (phrasing
     canonical / converse).  All nouns in swaps and contexts have the same token count (the modal count among the fresh nouns),
     so the state shapes agree across contexts.  Raw residual-stream states, no probe, no map.
        D_r(s|c) = h(x' in r, c) - h(x in r, c)
        CI_r = 1 - E_s Var_c[D_r] / E_{s,c} ||D_r - mean||^2 ;  RS = min(1, E||D_1-D_2||^2 / E(||D_1||^2+||D_2||^2))
        CA = mean_r(CI_r) * RS.   Also CA computed within each phrasing separately (contexts = other noun only).
     Constructed calibration with the model's own part vectors (carrier code, headline layer): concat by meaning, sum, copy by
     position.  Secondary CI_map: per context one orthogonal map + scale from the reference context (z0, canonical) fitted on
     train swaps (fitting nouns, same token count) in the top-16 principal subspace of train displacements, scored on test swaps.
 Headline layer: the E43 validation rule (whole-probe validation R2, layers below the last), because the function-chosen rule
 (validation-part one-role edit success) was never computed for these models.  All layers are reported as curves.
"""
import argparse, json, os, time
import numpy as np
import torch
import e4_pretrained as E
from e7_roles import PAIRS
from e9_behavior import QUESTIONS, fmt
from e11_tokens import spans
import e43_falsifier as F

NZ = 6          # context nouns
NSW = 30        # swaps per set
K_MAP = 16


# ------------------------------------------------------------------ task success (E43 'none' protocol)
@torch.no_grad()
def answer_logits(tok, mod, dev, prompts, cand):
    enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
    last = enc["attention_mask"].sum(1) - 1
    h = mod.base_model(**enc, use_cache=False).last_hidden_state
    hl = h[torch.arange(len(prompts), device=dev), last]
    lg = mod.get_output_embeddings()(hl).float()
    return torch.gather(lg, 1, torch.tensor(cand, device=dev)).cpu().numpy()


def task_success(ctx):
    tok, mod, dev, store, fr_n, ntok, first_tok, seed, small = (ctx[k] for k in ("tok", "mod", "dev", "store", "fr_n", "ntok", "first_tok", "seed", "small"))
    rng2 = np.random.default_rng(seed + 777)
    rows = []
    for rel, st in store.items():
        head = st["head"]
        for phi, tm in enumerate((st["canon"], st["conv"])):
            trip, nd = [], dict(total=0, dropped=0)
            for (x, y) in st["fresh_pairs"][:F.NT]:
                C = fr_n[rng2.integers(len(fr_n))]
                nd["total"] += 1
                if C in (x, y) or not (ntok[x] == ntok[y] == ntok[C]) or len({first_tok(x), first_tok(y), first_tok(C)}) < 3:
                    nd["dropped"] += 1; continue
                trip.append((x, y, C))
            if small:
                trip = trip[:48]
            Fa, Ga = [], []
            for b0 in range(0, len(trip), 12):
                tb = trip[b0:b0 + 12]
                sent = [tm.format(x=x, y=y) for x, y, _ in tb]
                cand = np.array([[first_tok(x), first_tok(y), first_tok(C)] for x, y, C in tb])
                Fa.append(answer_logits(tok, mod, dev, [head + fmt(t, QUESTIONS[rel][0]) for t in sent], cand).argmax(1))
                Ga.append(answer_logits(tok, mod, dev, [head + fmt(t, QUESTIONS[rel][1]) for t in sent], cand).argmax(1))
            Fa, Ga = np.concatenate(Fa), np.concatenate(Ga)
            rows.append(dict(rel=rel, phrasing=("canonical", "converse")[phi], n=len(trip), dropped=nd["dropped"], fig_acc=float((Fa == 0).mean()),
                             gnd_acc=float((Ga == 1).mean()), both=float(((Fa == 0) & (Ga == 1)).mean())))
            print("task", rel, rows[-1]["phrasing"], {k: round(v, 3) for k, v in rows[-1].items() if k.endswith("acc") or k == "both"}, "n", len(trip), flush=True)
    return rows


# ------------------------------------------------------------------ state extraction
@torch.no_grad()
def extract_sets(tok, mod, prompts, meta_pos, layers, dev, T1, T2, bs=32):
    """Returns P1[layer] (N, T1, D) and P2[layer] (N, T2, D) bf16 CPU.  P1 = sentence tokens zero-padded; P2 = n1 span, n2 span, period."""
    P1 = {li: [] for li in layers}; P2 = {li: [] for li in layers}
    for s in range(0, len(prompts), bs):
        b = tok(prompts[s:s + bs], padding=True, return_tensors="pt", return_offsets_mapping=True)
        offs = b.pop("offset_mapping").tolist()
        b = b.to(dev)
        hs = mod.base_model(**b, output_hidden_states=True).hidden_states
        Ps = [F.positions(o, *mp) for o, mp in zip(offs, meta_pos[s:s + bs])]
        B = len(Ps)
        i1 = torch.zeros(B, T1, dtype=torch.long); m1 = torch.zeros(B, T1, 1)
        i2 = torch.zeros(B, T2, dtype=torch.long)
        for i, P in enumerate(Ps):
            sl = P["sent"]; assert len(sl) <= T1
            i1[i, :len(sl)] = torch.tensor(sl); m1[i, :len(sl)] = 1
            p2 = list(P["n1"]) + list(P["n2"]) + [P["per"]]
            assert len(p2) == T2, f"noun token count differs in context: {len(p2)} vs {T2}"
            i2[i] = torch.tensor(p2)
        i1, m1, i2 = i1.to(dev), m1.to(dev), i2.to(dev)
        ar = torch.arange(B, device=dev)[:, None]
        for li in layers:
            h = hs[li]
            P1[li].append((h[ar, i1] * m1.to(h.dtype)).cpu())
            P2[li].append(h[ar, i2].cpu())
        del hs
    return {k: torch.cat(v) for k, v in P1.items()}, {k: torch.cat(v) for k, v in P2.items()}


# ------------------------------------------------------------------ CA
def ci_of(D):
    """D (ns, nc, F): share of displacement variance explained by the swap alone."""
    g = D.mean((0, 1))
    tot = ((D - g) ** 2).sum(-1).mean()
    within = ((D - D.mean(1, keepdim=True)) ** 2).sum(-1).mean()
    return float(1 - within / tot)


def rs_of(D1, D2):
    return float(min(1.0, ((D1 - D2) ** 2).sum(-1).mean() / (D1 ** 2 + D2 ** 2).sum(-1).mean()))


def ca_stats(D1, D2):
    """D1, D2 (ns, 2 phrasings, nz, F)."""
    def core(a, b):
        a = a.reshape(a.shape[0], -1, a.shape[-1]); b = b.reshape(b.shape[0], -1, b.shape[-1])
        c1, c2, rs = ci_of(a), ci_of(b), rs_of(a, b)
        return dict(CI1=c1, CI2=c2, RS=rs, CA=(c1 + c2) / 2 * rs)
    r = core(D1, D2)
    for p, nm in ((0, "can"), (1, "conv")):
        q = core(D1[:, p:p + 1], D2[:, p:p + 1])
        r["CA_" + nm] = q["CA"]; r["CI_" + nm] = (q["CI1"] + q["CI2"]) / 2; r["RS_" + nm] = q["RS"]
    return r


def displacements(S, nz):
    """S (2 roles, 2 phrasings, NN, nz, F) float -> D1, D2 each (nsw, 2, nz, F)."""
    return [(S[r][:, 1::2] - S[r][:, 0::2]).permute(1, 0, 2, 3) for r in range(2)]


def ci_map(Dtr, Dte):
    """Secondary: per context one orthogonal map + scale from the reference context (index 0) fitted on train swaps in the top-K
    principal subspace of the pooled train displacements; 1 - residual/variance of the test displacements across swaps."""
    ns, nc = Dtr.shape[0], Dtr.shape[1] * Dtr.shape[2]
    A = Dtr.reshape(ns * nc, -1); mu = A.mean(0)
    k = min(K_MAP, A.shape[0] - 1)
    V = torch.linalg.svd(A - mu, full_matrices=False)[2][:k].T
    Xtr = (Dtr.reshape(ns, nc, -1) - mu) @ V; Xte = (Dte.reshape(Dte.shape[0], nc, -1) - mu) @ V
    res = tot = 0.0
    for c in range(1, nc):
        X, Y = Xtr[:, 0], Xtr[:, c]
        U, Sg, Vh = torch.linalg.svd(X.T @ Y)
        R = U @ Vh; a = Sg.sum() / (X ** 2).sum()
        pred = a * Xte[:, 0] @ R
        res += float(((Xte[:, c] - pred) ** 2).sum(-1).mean())
        tot += float(((Xte[:, c] - Xte[:, c].mean(0)) ** 2).sum(-1).mean())
    return 1 - res / tot


def sent_len(tok, head, tm, x, y, rel):
    s0 = len(head) + len("Sentence: "); t = tm.format(x=x, y=y); a, b = spans(tm, x, y)
    o = tok(head + fmt(t, QUESTIONS[rel][0]), return_offsets_mapping=True)["offset_mapping"]
    return len(F.positions(o, s0, s0 + len(t), (s0 + a[0], s0 + a[1]), (s0 + b[0], s0 + b[1]))["sent"])


def build_specs(st, nouns, Z):
    """Order: (role, phrasing, noun, z).  Returns texts and (fig, gnd, phrasing) tuples."""
    texts, meta = [], []
    for r in range(2):
        for ph, tm in enumerate((st["canon"], st["conv"])):
            for n in nouns:
                for z in Z:
                    fig, gnd = (n, z) if r == 0 else (z, n)
                    texts.append((tm, tm.format(x=fig, y=gnd), fig, gnd))
    return texts


def pools(ctx, fit_n):
    ntok, fr_n = ctx["ntok"], ctx["fr_n"]
    from collections import Counter
    nstar = sorted(Counter(ntok[x] for x in fr_n).items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    Pf = [x for x in fr_n if ntok[x] == nstar]; Pt = [x for x in fit_n if ntok[x] == nstar]
    nsw = 6 if ctx["small"] else NSW
    nsw_te = min(nsw, (len(Pf) - NZ) // 2); nsw_tr = min(nsw, len(Pt) // 2)
    Z = Pf[:NZ]
    te = Pf[NZ:NZ + 2 * nsw_te]; tr = Pt[:2 * nsw_tr]
    return nstar, Z, te, tr


def ca_pass(ctx, fit_n, hl, calib_codes):
    tok, mod, dev, store, L = ctx["tok"], ctx["mod"], ctx["dev"], ctx["store"], ctx["L"]
    nstar, Z, te, tr = pools(ctx, fit_n)
    print("CA pool: nstar", nstar, "Z", Z, "swap nouns", len(te) // 2, "train swaps", len(tr) // 2, flush=True)
    assert len(te) >= 8 and len(tr) >= 8, "too few same-token-count nouns"
    layers = sorted(set(range(0, L + 1, 4)) | {int(hl)})
    out = dict(nstar=nstar, Z=Z, n_swaps_test=len(te) // 2, n_swaps_train=len(tr) // 2, layers=layers, rows=[])
    t0 = time.time()
    for rel, st in store.items():
        head = st["head"]; s0 = len(head) + len("Sentence: ")
        data = {}
        T1 = max(sent_len(tok, head, tm, te[0], Z[0], rel) for tm in (st["canon"], st["conv"]))
        T2 = 2 * nstar + 1
        for split, nouns in (("te", te), ("tr", tr)):
            specs = build_specs(st, nouns, Z)
            prompts, mpos = [], []
            for tm, t, fig, gnd in specs:
                a, b = spans(tm, fig, gnd)
                prompts.append(head + fmt(t, QUESTIONS[rel][0]))
                mpos.append((s0, s0 + len(t), (s0 + a[0], s0 + a[1]), (s0 + b[0], s0 + b[1])))
            data[split] = extract_sets(tok, mod, prompts, mpos, layers, dev, T1, T2)
        for li in layers:
            for pi, pset in enumerate(("P1", "P2")):
                Ds = {}
                for split, nouns in (("te", te), ("tr", tr)):
                    X = data[split][pi][li].float().to(dev)
                    S = X.reshape(2, 2, len(nouns), len(Z), -1)
                    Ds[split] = displacements(S, len(Z))
                    del X, S
                r = ca_stats(*Ds["te"])
                r["CImap"] = float(np.mean([ci_map(Ds["tr"][k], Ds["te"][k]) for k in range(2)]))
                out["rows"].append(dict(rel=rel, layer=li, pset=pset, **r))
                del Ds
            torch.cuda.empty_cache()
        print("CA", rel, {r["pset"] + "@" + str(r["layer"]): round(r["CA"], 3) for r in out["rows"] if r["rel"] == rel and r["layer"] == layers[len(layers) // 2]}, f"{time.time() - t0:.0f}s", flush=True)
        del data
    # constructed calibration with the model's own part codes (carrier, headline layer), no model forward
    T = torch.tensor(calib_codes, dtype=torch.float32)  # (n_te + Z, 16) rows for te nouns then Z
    idx = {n: i for i, n in enumerate(te + Z)}
    cal = {}
    for kind in ("concat_meaning", "sum", "copy_position"):
        vecs = []
        for r in range(2):
            for ph in range(2):
                for n in te:
                    for z in Z:
                        fig, gnd = (n, z) if r == 0 else (z, n)
                        cf, cg = T[idx[fig]], T[idx[gnd]]
                        first, second = (cf, cg) if ph == 0 else (cg, cf)
                        vecs.append({"concat_meaning": torch.cat([cf, cg]), "sum": cf + cg, "copy_position": torch.cat([first, second])}[kind])
        S = torch.stack(vecs).reshape(2, 2, len(te), len(Z), -1)
        cal[kind] = ca_stats(*displacements(S, len(Z)))
    out["calibration"] = cal
    return out


def make_pass2(args):
    def pass2(ctx):
        out = ctx["out"]
        rng = np.random.default_rng(ctx["seed"]); nouns = list(dict.fromkeys(E.NOUNS)); rng.shuffle(nouns)
        fit_n = nouns[:E.N_FIT]
        hl, code = ctx["sel_whole"]
        out["headline_layer"], out["headline_code"] = int(hl), code
        out["task"] = task_success(ctx)
        nstar, Z, te, tr = pools(ctx, fit_n)
        Tm = ctx["Tcodes"][("carrier", int(hl))]
        out["ca"] = ca_pass(ctx, fit_n, hl, Tm[[ctx["idx"][n] for n in te + Z]])
        return out
    return pass2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outdir", default="results/e56")
    ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    E.ALPHAS = np.logspace(-3, 9, 25)
    os.makedirs(a.outdir, exist_ok=True)
    fn = os.path.join(a.outdir, f"{a.model.replace('/', '_')}_s{a.seed}{'_small' if a.small else ''}.json")
    if os.path.exists(fn):
        raise SystemExit("done")
    r = F.run(a.model, a.seed, "cuda", fn, a.small, pass2=make_pass2(a))
    with open(fn + ".tmp", "w", encoding="utf-8") as f:
        json.dump(r, f)
    os.replace(fn + ".tmp", fn)
