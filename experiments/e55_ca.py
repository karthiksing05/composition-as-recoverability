"""E55: context-agnostic composition (CA) on the PARTS-BACK (E54) systems.  Registered in notes/audit/PLAN_R12.md.  No new part is ever fitted on.
Score (PLAN_R12, implemented exactly):  state h(w) of a whole with part x in role r1 / y in the other role, in context c = (other part y, phrasing).
  D_r(x->x'|c) = h(w with x' in r, c) - h(w with x in r, c).       Swaps use P_test parts only (x, x' from the first half of P_test, partners y from the second half).
  CI_r = 1 - E_s Var_c[D_r] / E_{s,c} ||D_r - E D_r||^2            (E D_r = grand mean over swaps and contexts; Var_c = population variance over contexts)
  RS   = E||D_1 - D_2||^2 / E(||D_1||^2 + ||D_2||^2)                (same swap, same context, in the two roles; capped at 1)
  CA   = mean_r CI_r x RS.
Mapping of "phrasing": L = canonical / converse (template and relation word drawn per sample); S = scene variant fixed / moved / occ (layout, distractor, slot order
drawn per sample); T = no phrasing variant exists in the format, contexts = (partner, event times, slot order).  The four wholes of one (swap, context) cell share every
random draw (same rng seed per variant block, draws do not depend on the parts), so they differ only in the swapped part.
State: references R0/R1/R2 = sys.state(b) (128-d); frontier = the E43 features sys.feat(b) at meta.layer (exactly what S5 reads; mention-order spans for L, slot order for S/T);
secondary 'aligned' = the same token states reordered by meaning with the true role slots (L: figure span, ground span, relation, final; S/T: figure slot, ground slot, other slots mean),
not defined for slot-attention variants.  All layers are reported as curves; the headline uses the layer E54 selected (meta.layer).
Frontier checkpoints of E54 were deleted by e54_train.py after selection, so each selected config is retrained with the identical recipe (config, data, init seed, fit seed) and
its ID / validation accuracy is compared with the E54 record (retrain_check).  S2 / S5 numbers always come from the E54 jsons.
Secondary: CI with one orthogonal map + scale per context (= phrasing / variant) fitted on P_train swaps (Procrustes onto the across-context mean displacement, in the top-32 PCs
of the P_train displacements), applied to P_test displacements; CI_proj = same PC projection without the map.
usage: python e55_ca.py --mode frontier|ref|calib|summary [--fmt L --arch llama --V 8 --seed 0] [--smoke]   (compute nodes only)"""
import argparse, json, os, sys, time
import numpy as np
import torch
import e54_data as D
import e54_encoder as En
import e54_ref as R
import e54_eval as Ev

ROOT = "/coc/flash10/ksingara3/compositionality-theory"
RES54 = f"{ROOT}/experiments/results/e54"
OUT = f"{ROOT}/experiments/results/e55"
FMT_ID = dict(L=1, S=2, T=3)
NVAR = dict(L=2, S=3, T=1)
VNAMES = dict(L=[0, 1], S=list(D.VARIANTS), T=["T"])
log = lambda *s: print(time.strftime("%H:%M:%S"), *s, flush=True)


# ---------------------------------------------------------------- paired wholes
def draw_design(ctx, fmt, V, seed, n_sw, n_ctx, split):
    """swaps x -> x' (n_sw ordered pairs) and partners Y (n_sw, n_ctx); split 'test' (halves of P_test) or 'train' (P_train, partner != x, x')."""
    rng = np.random.default_rng(55_000 + seed * 100 + FMT_ID[fmt] * 10 + (0 if split == "test" else 1))
    P = Ev.PA(ctx, fmt)[split]
    if split == "test":
        h = len(P) // 2; XP, YP = P[:h], P[h:]
        a = rng.integers(0, h, n_sw); b = (a + rng.integers(1, h, n_sw)) % h
        Y = rng.integers(0, len(YP), (n_sw, n_ctx))
        return XP[a], XP[b], YP[Y]
    pairs = [(i, j) for i in range(len(P)) for j in range(len(P)) if i != j]
    sel = rng.permutation(len(pairs))[:n_sw]; a = np.array([pairs[i][0] for i in sel]); b = np.array([pairs[i][1] for i in sel])
    Y = rng.integers(0, len(P), (len(a), n_ctx))
    for _ in range(200):
        bad = (Y == a[:, None]) | (Y == b[:, None])
        if not bad.any():
            break
        Y = np.where(bad, rng.integers(0, len(P), Y.shape), Y)
    return P[a], P[b], P[Y]


def paired_batches(ctx, fmt, x, xp, Y, seed, pool):
    """four lists of per-variant batches; returns (batches[4], flat order index).  Context j belongs to variant j // (C / nvar)."""
    S, C = Y.shape[:2]; nv = NVAR[fmt]; blk = C // nv; assert blk * nv == C
    out = [[], [], [], []]; order = []
    for v in range(nv):
        J = np.arange(v * blk, (v + 1) * blk)
        si = np.repeat(np.arange(S), len(J)); ji = np.tile(J, S)
        xv, xpv, yv = x[si], xp[si], Y[si, ji]
        order.append(si * C + ji)
        for k, (f, g) in enumerate([(xv, yv), (xpv, yv), (yv, xv), (yv, xpv)]):
            rng = np.random.default_rng(55_500 + seed * 100 + v)
            kw = dict(phr=v) if fmt == "L" else dict(variant=VNAMES[fmt][v])
            out[k].append(R.make_batch(ctx, fmt, f, g, rng, pool=pool, **kw))
    return [R.cat(o) for o in out], np.concatenate(order)


# ---------------------------------------------------------------- feature maps
def aligned_feat(m, b):
    """frontier token states reordered by meaning (oracle role slots); None when the variant has no input-aligned slots."""
    if m.slot:
        return None
    with torch.no_grad():
        h = m.state(b)
    d, T = m.d, m.T; c = h[:, :T, :d]; typ = h[:, :T, d]; n = len(c); ar = torch.arange(n, device=c.device)
    if m.fmt == "L":
        sp = torch.einsum("nst,ntd->nsd", b["span"], c); fg = b["fig"]
        fs, gs = sp[ar, fg], sp[ar, 1 - fg]
        tk = b["tokm"]; relm = ((tk >= D.REL_CANON) & (tk < D.REL_CANON + 2 * D.N_REL)).float()
        rel = torch.einsum("nt,ntd->nd", relm / relm.sum(1, keepdim=True).clamp(min=1), c)
        last = (typ == 1).sum(1).clamp(min=1) - 1
        return torch.cat([fs, gs, rel, c[ar, last]], 1)
    fs, gs = c[ar, b["fig"]], c[ar, b["gnd"]]
    parts = [fs, gs]
    if m.fmt == "S":
        om = torch.ones(n, T, dtype=torch.bool, device=c.device); om[ar, b["fig"]] = False; om[ar, b["gnd"]] = False
        parts.append((c * om[..., None]).sum(1))
    return torch.cat(parts, 1)


@torch.no_grad()
def batched(fn, b, bs=1000):
    return torch.cat([fn(R.sub(b, torch.arange(i, min(i + bs, b["n"]), device=b["fig"].device))) for i in range(0, b["n"], bs)])


def state_sets(sysm, batches, order, S, C, kind):
    """kind 'feat' (what S5 reads) or 'aligned'; -> 4 arrays (S, C, d) float64 in (swap, context) layout."""
    if kind == "aligned":
        fn = lambda b: aligned_feat(sysm, b)
        if getattr(sysm, "slot", False):
            return None
    else:
        fn = getattr(sysm, "feat", None) or sysm.state
    outs = []
    for b in batches:
        h = batched(fn, b).double().cpu().numpy(); full = np.zeros_like(h); full[order] = h
        outs.append(full.reshape(S, C, -1))
    return outs


# ---------------------------------------------------------------- the score
def ci_of(Dd):
    g = Dd.mean((0, 1)); tot = ((Dd - g) ** 2).sum(-1).mean(); within = ((Dd - Dd.mean(1, keepdims=True)) ** 2).sum(-1).mean()
    return float(1 - within / tot) if tot > 1e-12 else float("nan")


def score(Hs):
    D1, D2 = Hs[1] - Hs[0], Hs[3] - Hs[2]
    ci1, ci2 = ci_of(D1), ci_of(D2)
    num = ((D1 - D2) ** 2).sum(-1).mean(); den = ((D1 ** 2).sum(-1) + (D2 ** 2).sum(-1)).mean()
    rs = float(min(1.0, num / den)) if den > 1e-12 else float("nan")
    return dict(CI1=ci1, CI2=ci2, RS=rs, CA=float(np.mean([ci1, ci2]) * rs))


def rot_ci(Htr, Hte, nv_tr, nv_te, k=32):
    """per role: orthogonal map + scale per context group (variant) fitted on P_train swaps, scored on P_test swaps."""
    res = {}
    for r, (a, b) in enumerate([(0, 1), (2, 3)]):
        Dtr, Dte = Htr[b] - Htr[a], Hte[b] - Hte[a]
        S1, C1, d = Dtr.shape; S2, C2, _ = Dte.shape
        u, s, vt = np.linalg.svd(Dtr.reshape(-1, d) - 0, full_matrices=False); B = vt[:k]
        Ptr, Pte = Dtr @ B.T, Dte @ B.T
        ref = Ptr.mean(1)
        vid_tr = np.arange(C1) // (C1 // nv_tr); vid_te = np.arange(C2) // (C2 // nv_te)
        Dt = np.zeros_like(Pte)
        for v in range(nv_te):
            jt = vid_tr == v
            X = Ptr[:, jt].reshape(-1, B.shape[0]); Yr = np.repeat(ref[:, None], jt.sum(), 1).reshape(-1, B.shape[0])
            U, sv, Vt = np.linalg.svd(X.T @ Yr); Q = U @ Vt; a_ = sv.sum() / max((X ** 2).sum(), 1e-12)
            Dt[:, vid_te == v] = a_ * Pte[:, vid_te == v] @ Q
        res[f"CI{r + 1}_rot"] = ci_of(Dt); res[f"CI{r + 1}_proj"] = ci_of(Pte)
    res["CI_rot"] = float(np.nanmean([res["CI1_rot"], res["CI2_rot"]])); res["CI_proj"] = float(np.nanmean([res["CI1_proj"], res["CI2_proj"]]))
    return res


def full_score(sysm, te, tr, kind, S, C, Str, Ctr, rotate=True):
    Hs = state_sets(sysm, te[0], te[1], S, C, kind)
    if Hs is None:
        return None
    out = score(Hs)
    if rotate:
        Ht = state_sets(sysm, tr[0], tr[1], Str, Ctr, kind)
        out.update(rot_ci(Ht, Hs, NVAR_CUR[0], NVAR_CUR[0]))
    return out


NVAR_CUR = [1]


# ---------------------------------------------------------------- contexts
def make_ctx(V, seed, dev="cuda"):
    parts = D.make_parts(V); world = D.world()
    enc = En.train_encoder(world, parts["glyph"]["single"], dev, steps=6000, path=f"{ROOT}/data_ext/e54/enc_s{seed}.pt")
    for p in enc.parameters():
        p.requires_grad_(False)
    return dict(dev=dev, enc=enc, world=world, parts=parts, pairs=D.split_pairs(V), V=V)


def build_sets(ctx, fmt, V, seed, n_sw, n_ctx, n_sw_tr, n_ctx_tr):
    xs, xps, Y = draw_design(ctx, fmt, V, seed, n_sw, n_ctx, "test")
    te = paired_batches(ctx, fmt, xs, xps, Y, seed, Ev.PA(ctx, fmt)["test"])
    xs, xps, Y = draw_design(ctx, fmt, V, seed, n_sw_tr, n_ctx_tr, "train")
    tr = paired_batches(ctx, fmt, xs, xps, Y, seed + 7, Ev.PA(ctx, fmt)["train"])
    return te, tr


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def jsave(p, o):
    json.dump(o, open(p + ".tmp", "w"), indent=1, default=float); os.replace(p + ".tmp", p)


# ---------------------------------------------------------------- calibration systems
class Cal:
    def __init__(self, kind, fmt):
        self.kind, self.fmt = kind, fmt

    def state(self, b):
        tf, tg = b["Tfig"], b["Tgnd"]
        if self.kind == "meaning":
            return torch.cat([tf, tg], 1)
        if self.kind == "sum":
            return tf + tg
        if self.fmt == "L":
            first = (b["fig"] == 0)
        elif self.fmt == "S":
            first = torch.as_tensor(b["figleft"], device=tf.device)
        else:
            first = torch.ones(len(tf), dtype=torch.bool, device=tf.device)       # T: position = meaning (earlier event first)
        f1 = torch.where(first[:, None], tf, tg); f2 = torch.where(first[:, None], tg, tf)
        return torch.cat([f1, f2], 1)


def run_calib(a):
    res = {}
    for fmt in "LST":
        ctx = make_ctx(8, 0, a.dev)
        te, tr = build_sets(ctx, fmt, 8, 0, a.nsw, a.nctx, a.nsw_tr, a.nctx_tr)
        NVAR_CUR[0] = NVAR[fmt]
        for kind in ("meaning", "sum", "position"):
            c = Cal(kind, fmt)
            Hs = state_sets_plain(c, te[0], te[1], a.nsw, a.nctx)
            r = score(Hs)
            Ht = state_sets_plain(c, tr[0], tr[1], len(tr[1]) // a.nctx_tr, a.nctx_tr)
            r.update(rot_ci(Ht, Hs, NVAR[fmt], NVAR[fmt]))
            res[f"{fmt}/{kind}"] = r; log(fmt, kind, {k: round(v, 3) for k, v in r.items() if k in ("CA", "CI1", "CI2", "RS", "CI_rot")})
        del ctx
    return res


def state_sets_plain(c, batches, order, S, C):
    outs = []
    for b in batches:
        h = c.state(b).double().cpu().numpy(); full = np.zeros_like(h); full[order] = h; outs.append(full.reshape(S, C, -1))
    return outs


# ---------------------------------------------------------------- reference systems
def run_ref(a):
    out_p = f"{OUT}/ca_ref_V{a.V}_s{a.seed}{a.suffix}.json"; res = jload(out_p)
    ctx = make_ctx(a.V, a.seed, a.dev)
    ctx["ckdir"] = f"{ROOT}/data_ext/e54/ckpt_V{a.V}_sc1.0_s{a.seed}_a1"
    for fmt in a.fmts.split(","):
        te, tr = build_sets(ctx, fmt, a.V, a.seed, a.nsw, a.nctx, a.nsw_tr, a.nctx_tr); NVAR_CUR[0] = NVAR[fmt]
        Str = len(tr[1]) // a.nctx_tr
        for kind in ("r0", "r1", "r2"):
            key = f"{fmt}/{kind}"
            if key in res:
                continue
            s = R.load_or_train(ctx, fmt, kind, None, 3000, a.seed, "n20000_st3000", log)
            res[key] = dict(feat=full_score(s, te, tr, "feat", a.nsw, a.nctx, Str, a.nctx_tr)); log(key, {k: round(v, 3) for k, v in res[key]["feat"].items() if k in ("CA", "CI1", "CI2", "RS", "CI_rot")})
            jsave(out_p, res)
        del te, tr


# ---------------------------------------------------------------- frontier systems (retrained selected configs)
def run_frontier(a):
    import e54_train as Tr
    jp = f"{RES54}/stage2_{a.fmt}_{a.arch}_V{a.V}_sc1.0_s{a.seed}.json"; j54 = jload(jp)
    keys = [k for k in j54 if k.startswith(f"{a.fmt}/{a.arch}_")]
    if not keys:
        log("no completed system in", jp); return
    out_p = f"{OUT}/ca_{a.fmt}_{a.arch}_V{a.V}_s{a.seed}{a.suffix}.json"; res = jload(out_p)
    ctx = make_ctx(a.V, a.seed, a.dev); fmt = a.fmt
    te, tr = build_sets(ctx, fmt, a.V, a.seed, a.nsw, a.nctx, a.nsw_tr, a.nctx_tr); NVAR_CUR[0] = NVAR[fmt]
    Str = len(tr[1]) // a.nctx_tr
    ck = f"{ROOT}/data_ext/e55/fr_{a.fmt}_{a.arch}_V{a.V}_s{a.seed}"; os.makedirs(ck, exist_ok=True)
    data = {}
    for key in keys:
        var = key.split("/")[1][len(a.arch) + 1:]
        if key in res:
            continue
        meta = j54[key]["meta"]; best = meta["selected"]; cfg = meta["cfg"]; aug = var in ("a", "ar", "sa")
        m = Tr.Frontier(fmt, a.arch, cfg, var, seed=a.seed * 100 + best).to(a.dev)
        path = f"{ck}/{var}_c{best}{a.suffix}.pt"
        if os.path.exists(path):
            m.load_state_dict(torch.load(path, map_location=a.dev)); m.eval()
        else:
            if aug not in data:
                data[aug] = Tr.make_train_data(ctx, fmt, a.seed, 1.0, aug)
            t0 = time.time(); m.fit(data[aug], a.steps, bs=128, seed=a.seed, log=log); torch.save(m.state_dict(), path); log(key, "retrained", round(time.time() - t0), "s")
        m.eval()
        rv = np.random.default_rng(54_900 + a.seed)
        chk = dict(id=Tr.id_acc(ctx, fmt, m, rv), w=Tr.w_acc(ctx, fmt, m, rv), val=Tr.val_acc(ctx, fmt, m, rv)["acc"], id_e54=meta["id"], w_e54=meta["w"], val_e54=meta["val"]["acc"])
        log(key, "retrain_check", chk)
        layer = meta["layer"]; cands = [layer] if a.arch == "t5" else sorted(set(range(1, m.nl + 1, max(1, m.nl // 6))) | {m.nl} | {layer})
        r = dict(layer=layer, retrain_check=chk, curves={})
        for l in cands:
            m.layer = l
            row = {}
            for kind in ("feat", "aligned"):
                row[kind] = full_score(m, te, tr, kind, a.nsw, a.nctx, Str, a.nctx_tr, rotate=(l == layer))
            r["curves"][str(l)] = row
        m.layer = layer; r["chosen"] = r["curves"][str(layer)]
        res[key] = r; jsave(out_p, res)
        log(key, {k: (round(v["CA"], 3) if v else None) for k, v in r["chosen"].items()})
        del m


# ---------------------------------------------------------------- summary
def rank(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for u in np.unique(x):
        i = x == u; r[i] = r[i].mean()
    return r


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3:
        return float("nan"), int(ok.sum())
    a, b = rank(x[ok]), rank(y[ok])
    return float(np.corrcoef(a, b)[0, 1]), int(ok.sum())


def e54_scores(r):
    sm = r["S2"]["summary"]
    s2 = max(min(v["min_fig_to_C"], v["min_gnd_kept"]) for v in sm.values())
    k = min(v["kappa_sem"] for v in r["S5"].values())
    return s2, k


def run_summary(a):
    import glob
    rows = {}   # (sys, fmt, V) -> dict(list per metric)
    def add(key, seed, d):
        rows.setdefault(key, {}).setdefault(seed, {}).update(d)
    for p in sorted(glob.glob(f"{OUT}/ca_*_V*_s*.json")):
        b = os.path.basename(p)[3:-5]
        j = json.load(open(p)); parts = b.split("_")
        if parts[0] == "ref":
            V = int(parts[1][1:]); seed = int(parts[2][1:])
            for k, r in j.items():
                fmt, kind = k.split("/"); f = r["feat"]
                add((kind, fmt, V), seed, dict(CA=f["CA"], CI1=f["CI1"], CI2=f["CI2"], RS=f["RS"], CIrot=f["CI_rot"], CIproj=f["CI_proj"], CAal=f["CA"], S2=np.nan, kappa=np.nan))
            continue
        fmt, arch, V, seed = parts[0], parts[1], int(parts[2][1:]), int(parts[3][1:])
        j54 = json.load(open(f"{RES54}/stage2_{fmt}_{arch}_V{V}_sc1.0_s{seed}.json"))
        for k, r in j.items():
            var = k.split("/")[1][len(arch) + 1:]; c = r["chosen"]; f = c["feat"]; al = c.get("aligned")
            s2, kap = e54_scores(j54[k])
            add((f"{arch}_{var}", fmt, V), seed, dict(CA=f["CA"], CI1=f["CI1"], CI2=f["CI2"], RS=f["RS"], CIrot=f["CI_rot"], CIproj=f["CI_proj"], CAal=al["CA"] if al else np.nan, S2=s2, kappa=kap,
                                                      chk=abs(r["retrain_check"]["val"] - r["retrain_check"]["val_e54"]), lay=r["layer"]))
    mean = lambda d, m: float(np.nanmean([x.get(m, np.nan) for x in d.values()])) if any(not np.isnan(x.get(m, np.nan)) for x in d.values()) else float("nan")
    cols = ["CA", "CI1", "CI2", "RS", "kappa", "S2", "CIrot", "CIproj", "CAal"]
    L = ["E55 summary: context-agnostic composition (CA) on the E54 systems; seed means (n = seeds with both a CA run and an E54 S2/S5 record).", "",
         "| system | fmt | V | n | CA | CI_1 | CI_2 | RS | ridge kappa (S5k) | S2 edit | CI_rot (secondary) | CI_proj | CA_aligned | max|val-val_E54| |", "|" + "---|" * 14]
    agg = {}
    for key in sorted(rows, key=lambda k: (k[1], k[2], k[0])):
        d = rows[key]; m = {c: mean(d, c) for c in cols}; m["chk"] = float(np.nanmax([x.get("chk", np.nan) for x in d.values()])) if key[0] not in ("r0", "r1", "r2") else float("nan"); m["n"] = len(d)
        agg[key] = m
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {m['n']} | " + " | ".join(f"{m[c]:.3f}" for c in cols[:8]) + f" | {m['CAal']:.3f} | {m['chk']:.3f} |")
    ref = {k: v for k, v in agg.items() if k[0] in ("r0", "r1", "r2")}; fr = {k: v for k, v in agg.items() if k[0] not in ("r0", "r1", "r2")}
    L += ["", "Constructed calibration (same pipeline; part codes of each format at V = 8, seed 0):"]
    cal = jload(f"{OUT}/calib.json")
    for k, r in cal.items():
        L.append(f"  {k}: CA {r['CA']:.3f}  CI_1 {r['CI1']:.3f}  CI_2 {r['CI2']:.3f}  RS {r['RS']:.3f}  CI_rot {r['CI_rot']:.3f}")
    L += ["", "Correlations over frontier systems x formats x V (seed-mean rows):"]
    ca = [v["CA"] for v in fr.values()]; s2 = [v["S2"] for v in fr.values()]; kp = [v["kappa"] for v in fr.values()]; cr = [v["CIrot"] for v in fr.values()]; cl = [v["CAal"] for v in fr.values()]
    r_ca, n = spearman(ca, s2); r_k, _ = spearman(kp, s2); r_rot, _ = spearman(cr, s2); r_al, na = spearman(cl, s2)
    L.append(f"  rho(CA, S2) = {r_ca:.3f} (n={n});  rho(ridge kappa, S2) = {r_k:.3f};  |rho_CA| - |rho_kappa| = {abs(r_ca) - abs(r_k):.3f};  rho(CI_rot, S2) = {r_rot:.3f};  rho(CA_aligned, S2) = {r_al:.3f} (n={na})")
    for fmt in "LST":
        sel = [v for k, v in fr.items() if k[1] == fmt]
        L.append(f"  {fmt} only: rho(CA, S2) = {spearman([v['CA'] for v in sel], [v['S2'] for v in sel])[0]:.3f}, rho(kappa, S2) = {spearman([v['kappa'] for v in sel], [v['S2'] for v in sel])[0]:.3f} (n={len(sel)})")
    # per-seed rows
    ca_s, s2_s, kp_s = [], [], []
    for key, d in rows.items():
        if key[0] in ("r0", "r1", "r2"):
            continue
        for sd, x in d.items():
            ca_s.append(x["CA"]); s2_s.append(x["S2"]); kp_s.append(x["kappa"])
    L.append(f"  per-seed rows: rho(CA, S2) = {spearman(ca_s, s2_s)[0]:.3f}, rho(kappa, S2) = {spearman(kp_s, s2_s)[0]:.3f} (n={len(ca_s)})")
    # verdicts
    refs_ok = all(v["CA"] >= 0.8 for v in ref.values()); n_ref = len(ref)
    fr_hi = [k for k, v in fr.items() if not v["CA"] < 0.5]
    L += ["", "Prediction verdicts (registered in PLAN_R12, E55):"]
    L.append(f"(a) references CA >= 0.8, every frontier system CA < 0.5: references {sum(v['CA'] >= 0.8 for v in ref.values())}/{n_ref} rows >= 0.8 (min {min(v['CA'] for v in ref.values()):.3f}); "
             f"frontier {len(fr) - len(fr_hi)}/{len(fr)} rows < 0.5 (max {max(ca):.3f}, min {min(ca):.3f}) -> {'HELD' if refs_ok and not fr_hi else 'FAILED'}")
    if fr_hi:
        L.append("    frontier rows with CA >= 0.5: " + ", ".join(f"{k[1]}/{k[0]}/V{k[2]}={fr[k]['CA']:.2f}" for k in fr_hi))
    L.append(f"(b) Spearman rho(CA, S2 edit score) >= 0.7 over frontier systems x formats x V, rho(kappa, S2) reported: rho_CA = {r_ca:.3f}, rho_kappa = {r_k:.3f} -> {'HELD' if r_ca >= 0.7 else 'FAILED'}; "
             f"against-conditions: rho_CA < 0.3: {r_ca < 0.3}; |rho_CA| - |rho_kappa| < 0.1: {abs(r_ca) - abs(r_k) < 0.1}")
    # (c) +R: ar vs plain (no 'r'-only or 'a'-only variant was run in stage 2) and ar vs a does not exist
    dk, dc = [], []
    for (s, fmt, V), m in fr.items():
        if s.endswith("_ar") and (s[:-3] + "_plain", fmt, V) in fr:
            p = fr[(s[:-3] + "_plain", fmt, V)]; dk.append(m["kappa"] - p["kappa"]); dc.append(m["CA"] - p["CA"])
    if dk:
        L.append(f"(c) +R recovery loss raises kappa by >= 0.2 more than CA: stage 2 has no 'r'-only or 'a'-only arm, so the nearest contrast is ar vs plain (augmentation + recovery loss; n={len(dk)} format x V pairs): "
                 f"mean delta kappa = {np.mean(dk):.3f}, mean delta CA = {np.mean(dc):.3f}, difference = {np.mean(dk) - np.mean(dc):.3f} -> {'HELD' if np.mean(dk) - np.mean(dc) >= 0.2 else 'FAILED'} (confounded by augmentation; not the registered pure +R contrast)")
    txt = "\n".join(L) + "\n"
    open(f"{OUT}/summary.txt", "w").write(txt); print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="frontier"); ap.add_argument("--fmt", default="L"); ap.add_argument("--fmts", default="L,S,T"); ap.add_argument("--arch", default="llama")
    ap.add_argument("--V", type=int, default=8); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--dev", default="cuda")
    ap.add_argument("--nsw", type=int, default=48); ap.add_argument("--nctx", type=int, default=24); ap.add_argument("--nsw_tr", type=int, default=48); ap.add_argument("--nctx_tr", type=int, default=12)
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--suffix", default=""); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global OUT
    if a.smoke:
        a.nsw, a.nctx, a.nsw_tr, a.nctx_tr, a.steps = 8, 6, 8, 6, 30; a.suffix = "_smoke"; OUT = f"{ROOT}/experiments/results/e55/smoke"
    os.makedirs(OUT, exist_ok=True); os.makedirs(f"{ROOT}/data_ext/e55", exist_ok=True)
    if a.mode == "calib":
        jsave(f"{OUT}/calib{a.suffix}.json", run_calib(a))
    elif a.mode == "ref":
        run_ref(a)
    elif a.mode == "frontier":
        run_frontier(a)
    else:
        run_summary(a)


if __name__ == "__main__":
    main()
