"""E67 strong-form scores for the vector-state systems (PLAN_R15, Tests: U and E).

U  fixed reader.  A linear probe is fitted ONLY on P1/P2 wholes (generator tests/U_train.jsonl: old-chunk level-2 wholes, both
   phrasings) on the hidden state of the system at the final token of a whole (the whole is fed alone: BOS + 5 tokens), at one
   layer.  Two logistic read-outs: (i) where the top-level unit sits (unit span first or last = the unit boundary), (ii) whether
   the unit is the figure by meaning (the subject of the canonical relation; same answer in both phrasings).  Layer (and the L2
   strength) chosen on held-out P1/P2 wholes (split by chunk).  Test: tests/U_test.jsonl, P3-unit wholes in new roles, both
   phrasings; score of a whole = all four read-outs correct (2 read-outs x 2 phrasings).  If the generator wrote no U files the
   wholes are constructed from chunks.json (construct_U): old chunks -> train, new chunks -> test, random partner z, role = a
   (relation word, side) the chunk never filled for test, any role for train.
E  one-role edit by DAS interchange (PARTS-BACK S2, e49 QR parametrisation).  Base = [BOS, base whole, ';'], source = same ground
   with the new unit (target whole).  At layer li (the U layer) the states at all positions of whole + ';' are replaced by
   h + (h_src - h) Q Q^T (Q = d orthonormal columns); the model then scores three continuations: the target phrasing of the
   edited whole (correct), the unedited whole's phrasing (no_edit), and the edited unit with the wrong ground (wrong_ground).
   Both phrasings: statement -> paraphrase and paraphrase -> statement.  Success = correct in both.  Q is fitted on P1/P2 units
   (old chunks swapped between wholes, chunk-disjoint fit / validation), tested on P3 units (tests/E.jsonl).  Controls: random
   subspace of the same d, no edit, full replacement of the states."""
import json, os
import numpy as np
import torch, torch.nn.functional as F
from e67_data import (VOCAB, BOS, TMAX, SEP, REL, CONV, CANON, read_jsonl, enc, cand_logprobs)

DS = (8, 32)


# ================================================================= U
def construct_U(wd, rng, n=600):
    ch = json.load(open(os.path.join(wd, "chunks.json"), encoding="utf-8"))

    def etok():
        return f"e{int(rng.integers(120)):03d}{'ab'[int(rng.integers(2))]}"

    def whole(c, new_role, j, split):
        u = list(c["toks"])
        if new_role:
            filled = {(c["Rp"], "L"), (CONV[c["Rp"]], "R")}
            while True:
                Rq, side = REL[int(rng.integers(8))], "LR"[int(rng.integers(2))]
                if (Rq, side) not in filled:
                    break
        else:
            Rq, side = REL[int(rng.integers(8))], "LR"[int(rng.integers(2))]
        while True:
            z = etok()
            if z[1:4] not in (u[0][1:4], u[2][1:4]):
                break
        a1, a2 = (u, [z]) if side == "L" else ([z], u)
        st, pa = a1 + [Rq] + a2, a2 + [CONV[Rq]] + a1
        subj_unit = (side == "L") == (Rq in CANON)
        us, up = ((0, 3), (2, 5)) if side == "L" else ((2, 5), (0, 3))
        return dict(id=f"{split}_{j}", chunk=c["id"], k=c.get("k"), stmt=st, para=pa, stmt_unit=list(us), para_unit=list(up),
                    subject_is_unit=bool(subj_unit), Rq=Rq, side=side)
    tr = [whole(ch["old"][int(rng.integers(len(ch["old"])))], False, j, "Utrain") for j in range(n)]
    te = [whole(ch["new"][int(rng.integers(len(ch["new"])))], True, j, "Utest") for j in range(n)]
    return tr, te


def load_U(wd, seed):
    p = os.path.join(wd, "tests", "U_train.jsonl")
    if os.path.exists(p) and os.path.exists(os.path.join(wd, "tests", "U_test.jsonl")):
        return read_jsonl(p), read_jsonl(os.path.join(wd, "tests", "U_test.jsonl")), "generator"
    tr, te = construct_U(wd, np.random.default_rng(seed + 7))
    return tr, te, "constructed"


def U_rows(wholes):
    rows = []
    for wi, w in enumerate(wholes):
        for ph in ("stmt", "para"):
            rows.append(dict(w=wi, ph=ph, toks=w[ph], side=0 if w[ph + "_unit"][0] == 0 else 1, fig=int(w["subject_is_unit"]),
                             chunk=w["chunk"], k=w.get("k")))
    return rows


@torch.no_grad()
def hidden_last(model, rows, dev, bs=512):
    """(n_states, n, D): state at the final whole token, for every layer."""
    outs = None
    for a in range(0, len(rows), bs):
        sub = rows[a:a + bs]
        X = torch.zeros(len(sub), TMAX, dtype=torch.long)
        last = []
        for i, r in enumerate(sub):
            ids = [BOS] + enc(r["toks"]); X[i, :len(ids)] = torch.tensor(ids); last.append(len(ids) - 1)
        _, st = model.run(X.to(dev), collect=True)
        li = torch.tensor(last, device=dev)
        hs = [h[torch.arange(len(sub), device=dev), li].float().cpu() for h in st]
        outs = [[h] for h in hs] if outs is None else [o + [h] for o, h in zip(outs, hs)]
    return [torch.cat(o) for o in outs]


def fit_lr(X, y, l2, dev, iters=80):
    w = torch.zeros(X.shape[1], device=dev, requires_grad=True); b = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X @ w + b, y) + l2 * (w * w).sum()
        loss.backward(); return loss
    opt.step(closure)
    return w.detach(), b.detach()


def probe_predict(Xtr, ytr, Xte, l2, dev):
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-4
    Xa, Xb = ((Xtr - mu) / sd).to(dev), ((Xte - mu) / sd).to(dev)
    w, b = fit_lr(Xa, ytr.to(dev), l2, dev)
    return ((Xb @ w + b) > 0).long().cpu()


def whole_score(rows, ps, pf):
    """per-whole: all four read-outs right."""
    ok = {}
    for r, s, f in zip(rows, ps.tolist(), pf.tolist()):
        ok.setdefault(r["w"], []).append(s == r["side"] and f == r["fig"])
    return {w: bool(all(v)) for w, v in ok.items()}


def run_U(model, wd, dev, seed):
    tr_w, te_w, src = load_U(wd, seed)
    rtr, rte = U_rows(tr_w), U_rows(te_w)
    Htr, Hte = hidden_last(model, rtr, dev), hidden_last(model, rte, dev)
    side_tr = torch.tensor([r["side"] for r in rtr]).float(); fig_tr = torch.tensor([r["fig"] for r in rtr]).float()
    chunks = sorted({r["chunk"] for r in rtr}, key=str)
    held = set(chunks[::5])                                     # held-out P1/P2 wholes for layer selection (chunk-disjoint)
    isH = torch.tensor([r["chunk"] in held for r in rtr])
    hr = [r for r, h in zip(rtr, isH.tolist()) if h]
    sel = []
    for li, H in enumerate(Htr):
        for l2 in (1e-3, 1e-2, 1e-1, 1.0):
            ps = probe_predict(H[~isH], side_tr[~isH], H[isH], l2, dev); pf = probe_predict(H[~isH], fig_tr[~isH], H[isH], l2, dev)
            ws = whole_score(hr, ps, pf)
            sel.append(dict(layer=li, l2=l2, held_whole=float(np.mean(list(ws.values()))),
                            held_side=float((ps == torch.tensor([r["side"] for r in hr])).float().mean()),
                            held_fig=float((pf == torch.tensor([r["fig"] for r in hr])).float().mean())))
    best = max(sel, key=lambda s: (s["held_whole"], -s["layer"], s["l2"]))       # ties -> lower layer
    li, l2 = best["layer"], best["l2"]
    ps = probe_predict(Htr[li], side_tr, Hte[li], l2, dev); pf = probe_predict(Htr[li], fig_tr, Hte[li], l2, dev)
    ws = whole_score(rte, ps, pf)
    side_te = torch.tensor([r["side"] for r in rte]); fig_te = torch.tensor([r["fig"] for r in rte])
    items = [dict(whole=w, chunk=te_w[w]["chunk"], k=te_w[w].get("k"), correct=int(v)) for w, v in sorted(ws.items())]
    res = dict(u_source=src, n_train_wholes=len(tr_w), n_test_wholes=len(te_w), layer=li, l2=l2, heldout_whole=best["held_whole"],
               test_whole=float(np.mean(list(ws.values()))), test_side=float((ps == side_te).float().mean()),
               test_fig=float((pf == fig_te).float().mean()),
               test_whole_by_k={str(k): float(np.mean([i["correct"] for i in items if i["k"] == k])) for k in sorted({i["k"] for i in items}, key=str)},
               chance_whole=0.0625, layer_sweep=sel)
    return res, items, li


# ================================================================= E
def _fr(u, side, z, Rq):
    a1, a2 = (u, [z]) if side == "L" else ([z], u)
    return a1 + [Rq] + a2, a2 + [CONV[Rq]] + a1


def para_to_stmt(para, side, Rq):
    if side == "L":
        return para[2:5] + [Rq] + [para[0]]
    return [para[4]] + [Rq] + para[0:3]


def E_from_generator(rec, new_by_toks):
    ft = rec["ftypes"]; cands = rec["cands"]
    wg_para = cands[ft.index("wrong_ground")]
    Rq, side = rec["ground"][0], rec["side"]
    return dict(id=rec["id"], k=rec["k"], chunk=new_by_toks.get(tuple(rec["source_unit"])), base_stmt=rec["base_stmt"], base_para=rec["base_para"],
                tgt_stmt=rec["target_stmt"], tgt_para=rec["target_para"], wg_para=wg_para, wg_stmt=para_to_stmt(wg_para, side, Rq))


def E_train_items(old, rng, n, lo, hi):
    def etok(excl):
        while True:
            t = int(rng.integers(120))
            if t not in excl:
                return f"e{t:03d}{'ab'[int(rng.integers(2))]}"
    out = []
    pool = old[lo:hi]
    for j in range(n):
        i1, i2 = rng.choice(len(pool), 2, replace=False)
        c1, c2 = pool[i1], pool[i2]
        Rq, side = REL[int(rng.integers(8))], "LR"[int(rng.integers(2))]
        ex = {int(c[1:4]) for c in c1["toks"][::2] + c2["toks"][::2]}
        z = etok(ex); zs = etok(ex | {int(z[1:4])})
        bs, bp = _fr(c1["toks"], side, z, Rq); ts, tp = _fr(c2["toks"], side, z, Rq); ws, wp = _fr(c2["toks"], side, zs, Rq)
        out.append(dict(id=f"Etr_{j}", k=None, chunk=c2["id"], base_stmt=bs, base_para=bp, tgt_stmt=ts, tgt_para=tp, wg_para=wp, wg_stmt=ws))
    return out


def phases(items):
    """each item -> two phrasings: A statement->paraphrase, B paraphrase->statement; (base prefix, source prefix, [target, base, wrong-ground])."""
    A = [dict(bp=i["base_stmt"] + [SEP], sp=i["tgt_stmt"] + [SEP], c=[i["tgt_para"], i["base_para"], i["wg_para"]]) for i in items]
    B = [dict(bp=i["base_para"] + [SEP], sp=i["tgt_para"] + [SEP], c=[i["tgt_stmt"], i["base_stmt"], i["wg_stmt"]]) for i in items]
    return A, B


def batch_E(ph, dev):
    m, lp = len(ph), len(ph[0]["bp"])
    assert all(len(p["bp"]) == lp and len(p["sp"]) == lp for p in ph)
    X = torch.zeros(m * 3, TMAX, dtype=torch.long); S = torch.zeros(m, lp + 1, dtype=torch.long); st = []; en = []
    for i, p in enumerate(ph):
        S[i] = torch.tensor([BOS] + enc(p["sp"]))
        for j, c in enumerate(p["c"]):
            ids = [BOS] + enc(p["bp"]) + enc(c)
            X[i * 3 + j, :len(ids)] = torch.tensor(ids); st.append(1 + lp); en.append(len(ids))
    return X.to(dev), S.to(dev), torch.tensor(st, device=dev), torch.tensor(en, device=dev), lp


def e_scores(model, ph, li, Q, dev, grad=False):
    """(m,3) candidate log-probs after the edit; Q None = no edit, 'full' = replace states, tensor (D,d) orthonormal = interchange."""
    X, S, st, en, lp = batch_E(ph, dev)
    edit = None
    if Q is not None:
        with torch.no_grad():
            src = model.run(S, collect=True)[1][li].float().repeat_interleave(3, 0)

        def fn(h):
            seg, s = h[:, 1:lp + 1], src[:, 1:lp + 1].to(h.dtype)
            new = s if isinstance(Q, str) else seg + (s - seg) @ Q @ Q.T
            return torch.cat([h[:, :1], new, h[:, lp + 1:]], 1)
        edit = (li, fn)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        return cand_logprobs(model, X, st, en, edit=edit).reshape(-1, 3)


def e_correct(model, A, B, li, Q, dev, mb=128):
    a, b = [], []
    for s in range(0, len(A), mb):
        a.append(e_scores(model, A[s:s + mb], li, Q, dev).argmax(1).cpu()); b.append(e_scores(model, B[s:s + mb], li, Q, dev).argmax(1).cpu())
    a, b = torch.cat(a) == 0, torch.cat(b) == 0
    return a, b


def fit_das(model, li, D, d, trA, trB, vaA, vaB, dev, seed, steps=300, bs=48, lr_rel=0.05, every=50):
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(D, d, generator=g) / D ** 0.5).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([W], lr=lr_rel / D ** 0.5)
    rng = np.random.default_rng(seed)
    best = (-1.0, None, -1)
    for step in range(steps + 1):
        if step % every == 0:
            with torch.no_grad():
                Q = torch.linalg.qr(W)[0]
            a, b = e_correct(model, vaA, vaB, li, Q, dev)
            v = float((a & b).float().mean())
            if v > best[0]:
                best = (v, Q.detach().clone(), step)
        if step == steps:
            break
        idx = rng.choice(len(trA), bs, replace=False)
        Q = torch.linalg.qr(W)[0]
        loss = 0.0
        for P in (trA, trB):
            sc = e_scores(model, [P[i] for i in idx], li, Q, dev, grad=True)
            loss = loss + F.cross_entropy(sc, torch.zeros(len(idx), dtype=torch.long, device=dev))
        opt.zero_grad(); (loss / 2).backward(); opt.step()
    return best[1], dict(val_both=best[0], best_step=best[2], last_loss=float(loss) / 2)


def run_E(model, wd, li_sel, dev, seed, steps=200):
    """DAS at layers {U-selected, nL/4, nL/2} (a late layer cannot carry an edit to teacher-forced continuation tokens, whose own lower-layer
    states are computed from the unedited prefix); full replacement is also recorded at layer 0 (exact source run).  The headline (layer, d) is
    chosen by the fit-validation units (P1/P2 old chunks), never on P3."""
    for p in model.parameters():
        p.requires_grad_(False)
    ch = json.load(open(os.path.join(wd, "chunks.json"), encoding="utf-8"))
    new_by = {tuple(c["toks"]): c["id"] for c in ch["new"]}
    test = [E_from_generator(r, new_by) for r in read_jsonl(os.path.join(wd, "tests", "E.jsonl"))]
    rng = np.random.default_rng(seed + 11)
    old = ch["old"]; cut = int(len(old) * 2 / 3)
    tr = E_train_items(old, rng, 900, 0, cut); va = E_train_items(old, rng, 200, cut, len(old))
    trA, trB = phases(tr); vaA, vaB = phases(va); teA, teB = phases(test)
    nL = model.nL
    layers = sorted({int(li_sel), max(1, round(nL / 4)), max(1, round(nL / 2))})
    res = dict(layers=layers, u_layer=int(li_sel), n_test=len(test), n_fit=len(tr), n_val=len(va), steps=steps,
               positions="whole tokens + ';' (all positions after BOS)", rows=[])
    items = {}

    def rec(kind, li, d, Q, D, extra=None):
        a, b = e_correct(model, teA, teB, li, Q, dev)
        both = a & b
        res["rows"].append(dict(kind=kind, layer=li, d=d, D=D, acc_stmt_to_para=float(a.float().mean()), acc_para_to_stmt=float(b.float().mean()),
                                both=float(both.float().mean()), **(extra or {})))
        items[f"{kind}|{li}|{d}"] = both.int().tolist()
    with torch.no_grad():
        Dd = {li: model.run(batch_E(teA[:2], dev)[1], collect=True)[1][li].shape[-1] for li in [0] + layers}
    rec("full", 0, Dd[0], "full", Dd[0])
    for li in layers:
        D = Dd[li]
        rec("none", li, 0, None, D)
        rec("full", li, D, "full", D)
        gR = torch.Generator().manual_seed(seed + 5 + li)
        for d in DS:
            Qr = torch.linalg.qr(torch.randn(D, d, generator=gR).to(dev))[0]
            rec("rand", li, d, Qr, D)
            Q, info = fit_das(model, li, D, d, trA, trB, vaA, vaB, dev, seed * 100 + d + 7 * li, steps=steps)
            rec("das", li, d, Q, D, info)
    das = [r for r in res["rows"] if r["kind"] == "das"]
    b = max(das, key=lambda r: (r["val_both"], -r["layer"], -r["d"]))
    res["best_layer"], res["best_d_by_val"] = b["layer"], b["d"]
    item_list = [dict(id=t["id"], chunk=t["chunk"], k=t["k"], **{kk: v[i] for kk, v in items.items()}) for i, t in enumerate(test)]
    return res, item_list
