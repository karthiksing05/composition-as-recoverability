"""E66 WEAVE data generator (PLAN_R15 draft v2, Generator + Tests). Pure numpy/python. Reads no system outcome.

usage: python e66_weave_data.py --seeds 0,1 [--out_root experiments/results/e66/data] [--stats_only] [knobs...]
Writes per seed S under <out_root>/seed{S}/ : P1.jsonl P2.jsonl P3.jsonl (experiences: {"tokens":[...], phase, level, E, unit}),
tests/<split>.jsonl (leak-filtered), tests_all/<split>.jsonl (with "leak" flag), chunks.json, stats.json, and val/ (a second,
independent world with seed S+val_offset in the same layout, for config selection).

Token vocabulary: entities e{type:03d}{a|b} (120 types x 2 variants), held-out h{type:02d}{a|b} (60 types), relation words
r0..r3 (canonical) and c0..c3 (converse), separator ";". Statement = arg1 REL arg2 (arg = entity or a unit = a statement);
converse paraphrase = arg2 conv(REL) arg1. E1 = statement; E2 = statement ; paraphrase. Experiences <= 15 tokens.
A fact (x,R,y) == (y,conv R,x). Fact space is split once per world into pools: 0 old (P1/P2 background + old chunks),
1 P3 chunks, 2 new pairings for F0/M0 (so test facts never occur in any stream, by construction).
Role of a unit = (relation word, side L/R) at the surface. P3 chunk c is only ever seen as (Rp, L) in the statement and (conv Rp, R) in the
paraphrase, with its sticky partner y*; the false chunk of c is the cross-boundary trigram (b, Rp, y*).
Item: {id, split, k, variant, prefix, cands, label, ftypes, same_multiset, meta, leak}. Scoring: log-likelihood of prefix+cand (cands equal length).
"""
import argparse, json, os, sys, time
from collections import Counter
import numpy as np

SEP = ";"
NE, NH = 120, 60
REL = [f"r{i}" for i in range(4)] + [f"c{i}" for i in range(4)]
CONV = {REL[i]: REL[(i + 4) % 8] for i in range(8)}
CANON = set(REL[:4])
AMB_SPLITS = {"M2", "M3", "M3ctl", "M4a", "F2a", "Fabs"}
FLIP = {"a": "b", "b": "a"}


def flipv(t):
    return t[:-1] + FLIP[t[-1]]


def is_rel(t):
    return len(t) == 2 and t[0] in "rc"


def swap_para(a1, R, a2):
    return a2 + [CONV[R]] + a1


def even_windows(seq):
    return [tuple(seq[i:i + 3]) for i in range(0, len(seq) - 2, 2) if is_rel(seq[i + 1])]


class World:
    def __init__(s, a, seed):
        s.a, s.seed = a, seed
        s.rng = np.random.default_rng(seed)
        perm = s.rng.permutation(NE)
        w = 1.0 / np.arange(1, NE + 1) ** a.zipf
        w /= w.sum()
        s.ent_w = np.zeros(NE)
        s.ent_w[perm] = w
        s.ent_cum = np.cumsum(s.ent_w)
        u = s.rng.random((NE, 4, NE))
        p = np.where(u < a.pool_old, 0, np.where(u < a.pool_old + a.pool_p3, 1, 2)).astype(np.int8)
        s.pool = np.zeros((NE, 8, NE), np.int8)
        s.pool[:, :4, :] = p
        s.pool[:, 4:, :] = p.transpose(2, 1, 0)  # fact (t1,R,t2) == (t2,R+4,t1)
        s.used_facts = set()
        # Amendment 1: preferred partner sets (5 types per type, shared by both variants); held-out entities get one too
        s.pref = [s.rng.choice([t for t in range(NE) if t != u], 5, replace=False).tolist() for u in range(NE)]
        s.pref_h = [s.rng.choice(NE, 5, replace=False).tolist() for _ in range(NH)]

    def ptype(s, t1, excl=(), pref=None):
        """partner type for a level-1 statement: preferred set w.p. p_pref, else drawn like any entity."""
        pref = s.pref[t1] if pref is None else pref
        if s.rng.random() < s.a.p_pref:
            c = [t for t in pref if t not in excl and t != t1]
            if c:
                return c[int(s.rng.integers(len(c)))]
        return s.etype(tuple(excl) + (t1,))

    # ------------------------------------------------------------ sampling
    def etype(s, excl=()):
        while True:
            t = int(np.searchsorted(s.ent_cum, s.rng.random() * s.ent_cum[-1]))
            t = min(t, NE - 1)
            if t not in excl:
                return t

    def etok(s, t=None, v=None, excl=()):
        if t is None:
            t = s.etype(excl)
        if v is None:
            v = int(s.rng.integers(2))
        return f"e{t:03d}{'ab'[v]}"

    def rel(s):
        return REL[int(s.rng.integers(8))]

    @staticmethod
    def ty(tok):
        return int(tok[1:4])

    def fkey(s, t1, R, t2):
        r = REL.index(R)
        return (t1, r, t2) if r < 4 else (t2, r - 4, t1)

    def sample_fact(s, pool, uniform=False):
        while True:
            if uniform:
                t1, t2 = int(s.rng.integers(NE)), int(s.rng.integers(NE))
            else:
                t1 = s.etype()
                t2 = s.ptype(t1)
            if t1 == t2:
                continue
            R = s.rel()
            if s.pool[t1, REL.index(R), t2] != pool:
                continue
            k = s.fkey(t1, R, t2)
            if k in s.used_facts:
                continue
            s.used_facts.add(k)
            return t1, R, t2

    def make_chunk(s, cid, pool, k=None):
        t1, R, t2 = s.sample_fact(pool)
        toks = [s.etok(t1), R, s.etok(t2)]
        Rp = s.rel()
        y = s.etok(excl=(t1, t2))
        return dict(id=cid, toks=toks, Rp=Rp, y=y, k=k)

    # ------------------------------------------------------------ experiences
    def E(s, a1, R, a2, e2, phase, level, unit=-1):
        st = a1 + [R] + a2
        toks = st + [SEP] + swap_para(a1, R, a2) if e2 else st
        assert len(toks) <= 15
        return dict(tokens=toks, phase=phase, level=level, E=2 if e2 else 1, unit=unit)

    def l1_background(s, e2, phase):
        while True:
            t1 = s.etype()
            t2 = s.ptype(t1)
            R = s.rel()
            if t1 != t2 and s.pool[t1, REL.index(R), t2] == 0:
                break
        return s.E([s.etok(t1)], R, [s.etok(t2)], e2, phase, 1)

    def p1_exp(s, phase="P1"):
        e2 = s.rng.random() < s.a.e2_p1
        if s.rng.random() < s.a.chunk_rate1:
            c = s.old[s.pick_old()]
            return s.E(c["toks"][:1], c["toks"][1], c["toks"][2:], e2, phase, 1, c["id"])
        return s.l1_background(e2, phase)

    def pick_old(s):
        return int(np.searchsorted(s.old_cum, s.rng.random() * s.old_cum[-1]))

    def p2_exp(s, phase="P2"):
        c = s.old[s.pick_old()]
        e2 = s.rng.random() < s.a.e2_p2
        if s.rng.random() < s.a.p_false:
            return s.E(c["toks"], c["Rp"], [c["y"]], e2, phase, 2, c["id"])
        z = [s.etok(excl=(s.ty(c["toks"][0]), s.ty(c["toks"][2])))]
        R = s.rel()
        if s.rng.random() < 0.5:
            return s.E(c["toks"], R, z, e2, phase, 2, c["id"])
        return s.E(z, R, c["toks"], e2, phase, 2, c["id"])

    def build_streams(s):
        a = s.a
        # old chunks
        s.old = [s.make_chunk(f"o{i}", 0) for i in range(a.n_old)]
        w = 1.0 / np.arange(1, a.n_old + 1) ** a.chunk_zipf
        s.old_cum = np.cumsum(w[s.rng.permutation(a.n_old)])
        s.P1 = [s.p1_exp() for _ in range(a.n_p1)]
        s.P2 = [s.p2_exp() for _ in range(a.n_p2)]
        # padding first, so P3 chunks can be chosen to occur nowhere else (any variant of their surface)
        pad = [s.p1_exp("P3") if s.rng.random() > a.pad_l2 else s.p2_exp("P3") for _ in range(a.n_p3_pad)]
        seen = Counter()
        for e in s.P1 + s.P2 + pad:
            t_ = e["tokens"]
            for i in range(len(t_) - 2):
                seen[tuple(t_[i:i + 3])] += 1
        s.new = []
        for k in a.ks:
            for j in range(a.n_new_per_k):
                while True:
                    c = s.make_chunk(f"n{k}_{j}", 1, k)
                    u = c["toks"]
                    if not any(seen[(x, u[1], y)] for x in (u[0], flipv(u[0])) for y in (u[2], flipv(u[2]))):
                        break
                s.new.append(c)
        new_exps = []
        for c in s.new:
            for _ in range(c["k"]):
                if s.rng.random() < a.p3_sticky:
                    y = [c["y"]]
                else:
                    y = [s.etok(excl=(s.ty(c["toks"][0]), s.ty(c["toks"][2])))]
                new_exps.append(s.E(c["toks"], c["Rp"], y, True, "P3", 2, c["id"]))
            for _ in range(int(round((a.false_rate - 1.0) * c["k"]))):
                new_exps.append(s.E(c["toks"], c["Rp"], [c["y"]], False, "P3", 2, c["id"]))
        # held-out entities: one E2 experience each
        s.held = []
        for h in range(NH):
            v = int(s.rng.integers(2))
            ht = f"h{h:02d}{'ab'[v]}"
            R = s.rel()
            y = [s.etok(s.ptype(-1, pref=s.pref_h[h]))]
            side = "L" if s.rng.random() < 0.5 else "R"
            s.held.append(dict(tok=ht, type=h, v=v, R=R, side=side))
            new_exps.append(s.E([ht], R, y, True, "P3", 1, f"h{h}") if side == "L" else s.E(y, R, [ht], True, "P3", 1, f"h{h}"))
        P3 = new_exps + pad
        order = s.rng.permutation(len(P3))
        s.P3 = [P3[i] for i in order]
        s.all = s.P1 + s.P2 + s.P3
        s.tri = Counter()
        s.tri3 = Counter()
        s.exp_set = set()
        for ph, tri in (("P3", s.tri3), ("all", s.tri)):
            for e in (s.P3 if ph == "P3" else s.all):
                t = e["tokens"]
                for i in range(len(t) - 2):
                    tri[tuple(t[i:i + 3])] += 1
        for e in s.all:
            s.exp_set.add(tuple(e["tokens"]))
        s.tri_t = Counter()
        for e in s.all:
            t = s.tt(e["tokens"])
            for i in range(len(t) - 2):
                s.tri_t[t[i:i + 3]] += 1
        s.lib = {s.tt(c["toks"]) for c in s.old + s.new}
        s.p3_win5 = set()
        for e in s.P3:
            t = e["tokens"]
            for i in range(len(t) - 4):
                s.p3_win5.add(tuple(t[i:i + 5]))

    # ------------------------------------------------------------ items
    @staticmethod
    def tkey(t):
        return t[:-1] if (len(t) > 2 and t[0] in "eh") else t

    def tt(s, seq):
        return tuple(s.tkey(t) for t in seq)

    def leak_of(s, seqs, skip):
        """competing brackets (Amendment 1: at the TYPE level, any variant combination): every e-R-e window of the given
        sequences except chunk windows in skip that occurs anywhere in the stream."""
        skip = {s.tt(x) for x in skip}
        for q in seqs:
            for wdw in even_windows(q):
                w = s.tt(wdw)
                if w in skip:
                    continue
                if s.tri_t[w] > 0:
                    return True
        return False

    def top_parses(s, toks):
        """tops m (relation positions) of minimum-cost parses under the library of true chunks (type level): args = entity |
        library unit | composite (not two bare entities), cost 1 per composite; top = any two args. Returns (mins, cost)."""
        INF = float("inf")
        n = len(toks)
        rel = [is_rel(t) for t in toks]
        key = s.tt(toks)
        memo = {}

        def arg(i, j):
            r = memo.get((i, j))
            if r is not None:
                return r
            if j - i == 1:
                v = INF if rel[i] or toks[i] == SEP else 0.0
            elif key[i:j] in s.lib:
                v = 0.0
            else:
                v = INF
                for m in range(i + 1, j - 1):
                    if rel[m] and not (m - i == 1 and j - m == 2):
                        a, b = arg(i, m), arg(m + 1, j)
                        if a < INF and b < INF:
                            v = min(v, 1.0 + a + b)
            memo[(i, j)] = v
            return v
        opts = []
        for m in range(1, n - 1):
            if rel[m]:
                a, b = arg(0, m), arg(m + 1, n)
                if a < INF and b < INF:
                    opts.append((a + b, m))
        if not opts:
            return [], INF
        best = min(o[0] for o in opts)
        return [m for c, m in opts if c == best], best

    def ambiguous(s, prefix, cands, ftypes):
        """True when the item's meaning cannot be recovered uniquely by an ideal library parser (tie, or a boundary-break foil that also parses)."""
        if prefix:
            ms, c = s.top_parses(prefix[:-1])
            return len(ms) > 1
        for cd, f in zip(cands, ftypes):
            if f == "boundary_break" and s.top_parses(list(cd))[0]:
                return True
        return False

    def item(s, split, prefix, correct, foils, meta, leak_seqs=None, skip=(), k=None, variant=None, idx=0):
        cands = [correct] + [f[1] for f in foils]
        ft = ["correct"] + [f[0] for f in foils]
        L = len(correct)
        assert all(len(c) == L for c in cands), (split, cands)
        perm = s.rng.permutation(len(cands))
        cands = [cands[i] for i in perm]
        ft = [ft[i] for i in perm]
        label = ft.index("correct")
        ms = [sorted(c) == sorted(correct) for c in cands]
        leak = False
        if leak_seqs is not None:
            leak = s.leak_of(leak_seqs, set(skip)) or (split in AMB_SPLITS and s.ambiguous(prefix, cands, ft))
        return dict(id=f"{split}_{k}_{variant}_{idx}", split=split, k=k, variant=variant, prefix=prefix, cands=cands,
                    label=label, ftypes=ft, same_multiset=ms, meta=meta, leak=leak)

    def new_role(s, c):
        filled = {(c["Rp"], "L"), (CONV[c["Rp"]], "R")}
        while True:
            Rq, side = s.rel(), "L" if s.rng.random() < 0.5 else "R"
            if (Rq, side) not in filled:
                return Rq, side

    def unit_for(s, c, variant):
        u = list(c["toks"])
        if variant == "new":
            u = [flipv(u[0]), u[1], flipv(u[2])]
        return u

    def partner(s, c, excl_extra=()):
        ex = (s.ty(c["toks"][0]), s.ty(c["toks"][2])) + tuple(excl_extra)
        return s.etok(excl=ex)

    def frame(s, unit, Rq, side, z):
        a1, a2 = (unit, [z]) if side == "L" else ([z], unit)
        return a1, a2

    def m2_item(s, c, variant, split="M2", idx=0, fam="new"):
        u = s.unit_for(c, variant)
        Rq, side = s.new_role(c) if fam == "new" else (c["Rp"], "L")
        z = s.partner(c)
        a1, a2 = s.frame(u, Rq, side, z)
        stmt = a1 + [Rq] + a2
        correct = swap_para(a1, Rq, a2)
        zs = s.etok(excl=(s.ty(c["toks"][0]), s.ty(c["toks"][2]), s.ty(z)))
        ca1, ca2 = s.frame(u, Rq, side, zs)
        foils = [("noswap", a1 + [CONV[Rq]] + a2), ("swap_noconv", a2 + [Rq] + a1), ("wrongcopy", swap_para(ca1, Rq, ca2)),
                 ("unitbreak", s.break_top(correct, 1 if side == "L" else 3))]
        return s.item(split, stmt + [SEP], correct, foils, dict(chunk=c["id"], Rq=Rq, side=side, unit=u), leak_seqs=[stmt, correct],
                      skip=[tuple(u)], k=c["k"], variant=variant, idx=idx)

    @staticmethod
    def break_top(seq, ri):
        q = list(seq)
        q[ri - 1], q[ri + 1] = q[ri + 1], q[ri - 1]
        return q

    def f2a_item(s, c, variant, split, idx, partner_sticky):
        u = s.unit_for(c, variant)
        Rq, side = s.new_role(c)
        z = c["y"] if partner_sticky else s.partner(c)
        a1, a2 = s.frame(u, Rq, side, z)
        correct = a1 + [Rq] + a2
        foil = [u[0], u[1], z, Rq, u[2]]
        return s.item(split, [], correct, [("boundary_break", foil)], dict(chunk=c["id"], Rq=Rq, side=side, unit=u),
                      leak_seqs=[correct, foil], skip=[tuple(u)], k=c["k"], variant=variant, idx=idx)

    # F2b (foil keeping a false chunk intact) was dropped after the pilot: side-confounded (PLAN_R15 Pilot).

    def unit_pair_exps(s, ids=None):
        return None

    def build_tests(s):
        a, T = s.a, {}
        new = s.new
        T["F2a"], T["Fabs"], T["M2"] = [], [], []
        for c in new:
            for j in range(a.items_per_chunk):
                T["F2a"].append(s.f2a_item(c, "same", "F2a", j, True))
                for var in ("same", "new"):
                    T["Fabs"].append(s.f2a_item(c, var, "Fabs", j, False))
                    T["M2"].append(s.m2_item(c, var, "M2", j))
        # F0, M0 (new pairings from pool 2)
        T["F0"], T["M0"] = [], []
        for j in range(a.n_f0):
            t1, R, t2 = s.sample_fact(2, uniform=True)
            x, y = s.etok(t1), s.etok(t2)
            T["F0"].append(s.item("F0", [], [x, R, y], [("scramble_a", [x, y, R]), ("scramble_b", [R, x, y])], {}, idx=j))
            t1, R, t2 = s.sample_fact(2, uniform=True)
            x, y = s.etok(t1), s.etok(t2)
            ys = s.etok(excl=(t1, t2))
            T["M0"].append(s.item("M0", [x, R, y, SEP], [y, CONV[R], x],
                                  [("noswap", [x, CONV[R], y]), ("swap_noconv", [y, R, x]), ("wrongcopy", [ys, CONV[R], x])], {}, idx=j))
        # M1: one-shot held-out entity in every role other than the seen one
        T["M1"] = []
        for h in s.held:
            roles = [(R, sd) for R in REL for sd in "LR" if (R, sd) != (h["R"], h["side"])]
            for ri in s.rng.permutation(len(roles))[:a.m1_roles]:
                Rq, side = roles[ri]
                for var in ("same", "new"):
                    ht = h["tok"] if var == "same" else flipv(h["tok"])
                    y = s.etok()
                    ys = s.etok(excl=(s.ty(y),))
                    a1, a2 = ([ht], [y]) if side == "L" else ([y], [ht])
                    a1s, a2s = ([ht], [ys]) if side == "L" else ([ys], [ht])
                    st = a1 + [Rq] + a2
                    T["M1"].append(s.item("M1", st + [SEP], swap_para(a1, Rq, a2),
                                          [("noswap", a1 + [CONV[Rq]] + a2), ("swap_noconv", a2 + [Rq] + a1),
                                           ("wrongcopy", swap_para(a1s, Rq, a2s))], dict(held=h["tok"], Rq=Rq, side=side),
                                          variant=var, idx=len(T["M1"])))
        # M3 / depth-2 control (old chunks)
        T["M3"], T["M3ctl"] = [], []
        for j in range(a.n_m3):
            c = s.old[s.pick_old()]
            Rq, R2 = s.rel(), s.rel()
            z = s.etok(excl=(s.ty(c["toks"][0]), s.ty(c["toks"][2])))
            side = "L" if s.rng.random() < 0.5 else "R"
            u5 = c["toks"] + [R2, z] if side == "L" else [z, R2] + c["toks"]
            w = s.etok()
            ws = s.etok(excl=(s.ty(w),))
            a1, a2 = (u5, [w]) if side == "L" else ([w], u5)
            a1s, a2s = (u5, [ws]) if side == "L" else ([ws], u5)
            st = a1 + [Rq] + a2
            cor = swap_para(a1, Rq, a2)
            T["M3"].append(s.item("M3", st + [SEP], cor, [("noswap", a1 + [CONV[Rq]] + a2), ("swap_noconv", a2 + [Rq] + a1),
                                                          ("wrongcopy", swap_para(a1s, Rq, a2s)),
                                                          ("unitbreak", s.break_top(cor, 1 if side == "L" else 5))],
                                  dict(chunk=c["id"]), leak_seqs=[st, cor], skip=[tuple(c["toks"])], variant="d3", idx=j))
            c1, c2, c3 = c, s.old[s.pick_old()], s.old[s.pick_old()]
            U1, U2, U3 = c1["toks"], c2["toks"], c3["toks"]
            a1, a2 = (U1, U2) if side == "L" else (U2, U1)
            a1s, a2s = (U1, U3) if side == "L" else (U3, U1)
            st = a1 + [Rq] + a2
            cor = swap_para(a1, Rq, a2)
            T["M3ctl"].append(s.item("M3ctl", st + [SEP], cor, [("noswap", a1 + [CONV[Rq]] + a2), ("swap_noconv", a2 + [Rq] + a1),
                                                               ("wrongcopy", swap_para(a1s, Rq, a2s)),
                                                               ("unitbreak", s.break_top(cor, 3))],
                                     dict(chunks=[c1["id"], c2["id"]]), leak_seqs=[st, cor],
                                     skip=[tuple(U1), tuple(U2)], variant="d2", idx=j))
        # M4: old items after P3 (forgetting): old chunk in a seen role; level-1 old-pool pairings from P1 distribution
        T["M4a"], T["M4b"] = [], []
        for j in range(a.n_m4):
            c = s.old[s.pick_old()]
            z = s.partner(c)
            a1, a2 = c["toks"], [z]
            zs = s.etok(excl=(s.ty(c["toks"][0]), s.ty(c["toks"][2]), s.ty(z)))
            st = a1 + [c["Rp"]] + a2
            T["M4a"].append(s.item("M4a", st + [SEP], swap_para(a1, c["Rp"], a2),
                                   [("noswap", a1 + [CONV[c["Rp"]]] + a2), ("swap_noconv", a2 + [c["Rp"]] + a1),
                                    ("wrongcopy", swap_para(a1, c["Rp"], [zs])), ("unitbreak", s.break_top(swap_para(a1, c["Rp"], a2), 1))],
                                   dict(chunk=c["id"]), leak_seqs=[st, swap_para(a1, c["Rp"], a2)], skip=[tuple(c["toks"])], idx=j))
            e = s.P1[int(s.rng.integers(len(s.P1)))]
            while e["level"] != 1 or e["unit"] != -1:
                e = s.P1[int(s.rng.integers(len(s.P1)))]
            x, R, y = e["tokens"][:3]
            ys = s.etok(excl=(s.ty(x), s.ty(y)))
            T["M4b"].append(s.item("M4b", [x, R, y, SEP], [y, CONV[R], x],
                                   [("noswap", [x, CONV[R], y]), ("swap_noconv", [y, R, x]), ("wrongcopy", [ys, CONV[R], x])], {}, idx=j))
        # M4c (Amendment 1): level-1 retention probe per new chunk = P1 level-1 statements that contain one of the chunk's
        # entity types; meta.chunk is the new chunk id, so M2 can be reported on chunks whose level-1 statements are still answered
        by_type = {}
        for e in s.P1:
            if e["level"] == 1 and e["unit"] == -1:
                for tk in (e["tokens"][0], e["tokens"][2]):
                    by_type.setdefault(s.ty(tk), []).append(e)
        T["M4c"] = []
        for c in new:
            for ti, tk in enumerate((c["toks"][0], c["toks"][2])):
                pool_ = by_type.get(s.ty(tk), [])
                if not pool_:
                    continue
                e = pool_[int(s.rng.integers(len(pool_)))]
                x, R, y = e["tokens"][:3]
                ys = s.etok(excl=(s.ty(x), s.ty(y)))
                T["M4c"].append(s.item("M4c", [x, R, y, SEP], [y, CONV[R], x],
                                       [("noswap", [x, CONV[R], y]), ("swap_noconv", [y, R, x]), ("wrongcopy", [ys, CONV[R], x])],
                                       dict(chunk=c["id"], ent=s.ty(tk)), k=c["k"], variant="ret", idx=len(T["M4c"])))
        s.tests = T

    def build_U_E(s):
        a = s.a
        def whole(c, variant, k, role_new, split, idx):
            u = s.unit_for(c, variant)
            Rq, side = s.new_role(c) if role_new else (s.rel(), "L" if s.rng.random() < 0.5 else "R")
            z = s.partner(c)
            a1, a2 = s.frame(u, Rq, side, z)
            st, pa = a1 + [Rq] + a2, swap_para(a1, Rq, a2)
            subj_unit = (side == "L") == (Rq in CANON)
            us, up = (0, 3) if side == "L" else (2, 5), (2, 5) if side == "L" else (0, 3)
            def subj(span_u, other):
                return span_u if subj_unit else other
            sS = subj(us, (4, 5) if side == "L" else (0, 1))
            sP = subj(up, (0, 1) if side == "L" else (4, 5))
            return dict(id=f"{split}_{idx}", chunk=c["id"], k=k, stmt=st, para=pa, stmt_unit=list(us), para_unit=list(up),
                        stmt_subject=list(sS), para_subject=list(sP), subject_is_unit=bool(subj_unit), Rq=Rq, side=side)
        U = {"train": [whole(s.old[s.pick_old()] | dict(k=None), "same", None, False, "Utrain", j) for j in range(a.n_u)], "test": []}
        for j in range(a.n_u):
            c = s.new[int(s.rng.integers(len(s.new)))]
            U["test"].append(whole(c, "same", c["k"], True, "Utest", j))
        E = []
        for j in range(a.n_e):
            c1, c2 = s.new[int(s.rng.integers(len(s.new)))], s.new[int(s.rng.integers(len(s.new)))]
            if c1["id"] == c2["id"]:
                continue
            Rq, side = s.new_role(c1)
            z = s.partner(c1)
            zs = s.etok(excl=(s.ty(z), s.ty(c1["toks"][0]), s.ty(c1["toks"][2])))
            def sp(u, zz):
                a1, a2 = s.frame(u, Rq, side, zz)
                return a1 + [Rq] + a2, swap_para(a1, Rq, a2)
            bs, bp = sp(c1["toks"], z)
            ts, tp = sp(c2["toks"], z)
            _, wg = sp(c2["toks"], zs)
            E.append(dict(id=f"E_{j}", k=c1["k"], k_src=c2["k"], base_stmt=bs, base_para=bp, source_unit=c2["toks"], target_stmt=ts,
                          target_para=tp, ground=[Rq, z], side=side, base_unit_span=[0, 3] if side == "L" else [2, 5],
                          cands=[tp, bp, wg], ftypes=["correct", "no_edit", "wrong_ground"], label=0))
        s.U, s.E_items = U, E

    # ------------------------------------------------------------ weak references (design check only)
    def weak_scores(s, it):
        n = len(it["cands"])
        full = [tuple(it["prefix"] + c) for c in it["cands"]]
        w0 = np.array([1.0 if f in s.exp_set else 0.0 for f in full])
        if it["prefix"]:
            stmt = it["prefix"][:-1]
            w1 = np.array([sum(1 for x, y in zip(c, stmt) if x == y) for c in it["cands"]], float)
            i = next(i for i, t in enumerate(stmt) if is_rel(t))
            pred = stmt[i + 1:] + [CONV[stmt[i]]] + stmt[:i]
            w2 = np.array([sum(1 for x, y in zip(c, pred) if x == y) for c in it["cands"]], float)
        else:
            w1 = np.zeros(n)
            w2 = None
        out = {}
        for nm, v in (("W0", w0), ("W1", w1), ("W2", w2)):
            if v is None:
                out[nm] = None
                continue
            m = v.max()
            tied = np.where(v == m)[0]
            out[nm] = (1.0 / len(tied)) if it["label"] in tied else 0.0
        # rule-based design check (never a model): prefer the candidate with most trigrams (any offset) seen in the stream
        def ntri(c):
            q = list(it["prefix"]) + list(c)
            return sum(1 for i in range(len(q) - 2) if s.tri[tuple(q[i:i + 3])] > 0)
        v = np.array([ntri(c) for c in it["cands"]], float)
        tied = np.where(v == v.max())[0]
        out["seen_trigram"] = (1.0 / len(tied)) if it["label"] in tied else 0.0
        # diagnostic (not one of the plan's references): right-branching rule, a seen level-1 trigram after the first relation
        if not it["prefix"]:
            v = np.array([1.0 if s.tri[tuple(c[2:5])] > 0 else 0.0 for c in it["cands"]])
            tied = np.where(v == v.max())[0]
            out["W2r_diag"] = (1.0 / len(tied)) if it["label"] in tied else 0.0
        return out

    # ------------------------------------------------------------ stats
    def stats(s):
        a = s.a
        st = {"phases": {}}
        for ph, L in (("P1", s.P1), ("P2", s.P2), ("P3", s.P3)):
            nt = sum(len(e["tokens"]) for e in L)
            st["phases"][ph] = dict(experiences=len(L), tokens=nt, mean_len=round(nt / max(len(L), 1), 2),
                                    max_len=max(len(e["tokens"]) for e in L), E2_share=round(float(np.mean([e["E"] == 2 for e in L])), 3))
        cnt = Counter()
        for e in s.all:
            half = e["tokens"][:e["tokens"].index(SEP)] if SEP in e["tokens"] else e["tokens"]
            for i in range(len(half) - 2):
                cnt[("S",) + tuple(half[i:i + 3])] += 1
        def ratios(chs):
            tk, hf, ex = [], [], []
            for c in chs:
                U = tuple(c["toks"])
                F = (U[2], c["Rp"], c["y"])
                u_t, f_t = s.tri[U], s.tri[F]
                u_h, f_h = cnt[("S",) + U], cnt[("S",) + F]
                tk.append(f_t / max(u_t, 1)); hf.append(f_h / max(u_h, 1))
            return dict(token_ngram_ratio_median=round(float(np.median(tk)), 3), stmt_half_ratio_median=round(float(np.median(hf)), 3),
                        n=len(chs))
        st["freq_match_old"] = ratios(s.old)
        st["freq_match_new_by_k"] = {k: ratios([c for c in s.new if c["k"] == k]) for k in a.ks}
        # distinct new P3 chunks per k: unit surface presented exactly k times in P3 and never in P1/P2
        p12 = Counter()
        for e in s.P1 + s.P2:
            t = e["tokens"]
            for i in range(len(t) - 2):
                p12[tuple(t[i:i + 3])] += 1
        st["distinct_new_chunks_per_k"] = {}
        for k in a.ks:
            cs = [c for c in s.new if c["k"] == k]
            ok = [c for c in cs if p12[tuple(c["toks"])] == 0 and s.tri3[tuple(c["toks"])] >= k]
            st["distinct_new_chunks_per_k"][k] = dict(chunks=len(cs), distinct_surfaces=len({tuple(c["toks"]) for c in cs}), unseen_before_P3=len(ok))
        # leak
        st["leak"] = {}
        for sp, items in s.tests.items():
            nl = sum(it["leak"] for it in items)
            st["leak"][sp] = dict(items_before=len(items), leaked=nl, leak_rate=round(nl / max(len(items), 1), 3), items_after=len(items) - nl)
        for sp in ("F2a", "Fabs", "M2"):
            by = {}
            for it in s.tests[sp]:
                by.setdefault(f"k{it['k']}_{it['variant']}", []).append(it)
            st["leak"][sp]["by_k_variant"] = {kk: dict(before=len(v), after=sum(not i["leak"] for i in v)) for kk, v in sorted(by.items())}
        # M2 surface share by variant
        sh = {}
        for it in s.tests["M2"]:
            u = tuple(it["meta"]["unit"])
            stmt = tuple(it["prefix"][:-1])
            r = sh.setdefault(it["variant"], [0, 0, 0])
            r[0] += 1; r[1] += s.tri3[u] > 0; r[2] += stmt in s.p3_win5
        st["M2_surface_in_P3"] = {v: dict(items=r[0], unit_surface_share=round(r[1] / r[0], 3), prompt_statement_share=round(r[2] / r[0], 3))
                                  for v, r in sh.items()}
        # weak references (design check, rule-based, not systems under test)
        wk = {}
        def acc(items, key):
            v = [s.weak_scores(i)[key] for i in items]
            v = [x for x in v if x is not None]
            return round(float(np.mean(v)), 3) if v else None
        for sp in ("M2", "F2a", "Fabs"):
            for k in a.ks:
                for var in ("same", "new"):
                    its = [i for i in s.tests[sp] if i["k"] == k and i["variant"] == var and not i["leak"]]
                    if its:
                        keys = ["W0", "W1", "W2", "seen_trigram"] + (["W2r_diag"] if sp != "M2" else [])
                        wk[f"{sp}_k{k}_{var}"] = dict(n=len(its), chance=round(float(np.mean([1 / len(i["cands"]) for i in its])), 3),
                                                      **{kk: acc(its, kk) for kk in keys})
        st["weak_design_check"] = wk
        return st

    # ------------------------------------------------------------ output
    def write(s, d, stats_only=False):
        os.makedirs(d, exist_ok=True)
        if not stats_only:
            for ph, L in (("P1", s.P1), ("P2", s.P2), ("P3", s.P3)):
                with open(os.path.join(d, f"{ph}.jsonl"), "w", encoding="utf-8") as f:
                    for e in L:
                        f.write(json.dumps(e) + "\n")
            for sub, flt in (("tests", True), ("tests_all", False)):
                os.makedirs(os.path.join(d, sub), exist_ok=True)
                for sp, items in s.tests.items():
                    with open(os.path.join(d, sub, f"{sp}.jsonl"), "w", encoding="utf-8") as f:
                        for it in items:
                            if flt and it["leak"]:
                                continue
                            f.write(json.dumps(it) + "\n")
            for nm, L in (("U_train", s.U["train"]), ("U_test", s.U["test"]), ("E", s.E_items)):
                with open(os.path.join(d, "tests", f"{nm}.jsonl"), "w", encoding="utf-8") as f:
                    for it in L:
                        f.write(json.dumps(it) + "\n")
            with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as f:
                json.dump(dict(old=s.old, new=s.new, held=s.held), f)
        with open(os.path.join(d, "stats.json"), "w", encoding="utf-8") as f:
            json.dump(s.stats(), f, indent=1)


def make_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1"); ap.add_argument("--out_root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results/e66/data"))
    ap.add_argument("--stats_only", action="store_true"); ap.add_argument("--no_val", action="store_true"); ap.add_argument("--val_offset", type=int, default=1000)
    ap.add_argument("--zipf", type=float, default=0.6); ap.add_argument("--chunk_zipf", type=float, default=0.6)
    ap.add_argument("--n_old", type=int, default=150); ap.add_argument("--n_new_per_k", type=int, default=100)
    ap.add_argument("--ks", default="2,4,8")
    ap.add_argument("--p_false", type=float, default=0.9, help="P2: prob a level-2 statement uses the chunk's sticky partner (false chunk)")
    ap.add_argument("--p3_sticky", type=float, default=1.0)
    ap.add_argument("--false_rate", type=float, default=5.0, help="false chunks presented at this multiple of the statement rate in P3 (extra E1 level-2 sticky statements, no paraphrase)")
    ap.add_argument("--e2_p1", type=float, default=0.5); ap.add_argument("--e2_p2", type=float, default=0.2)
    ap.add_argument("--chunk_rate1", type=float, default=0.5)
    ap.add_argument("--n_p1", type=int, default=20000); ap.add_argument("--n_p2", type=int, default=20000); ap.add_argument("--n_p3_pad", type=int, default=15000)
    ap.add_argument("--pad_l2", type=float, default=0.5)
    ap.add_argument("--pool_old", type=float, default=0.6); ap.add_argument("--pool_p3", type=float, default=0.15)
    ap.add_argument("--items_per_chunk", type=int, default=6)
    ap.add_argument("--n_f0", type=int, default=500); ap.add_argument("--m1_roles", type=int, default=4)
    ap.add_argument("--n_m3", type=int, default=1000); ap.add_argument("--n_m4", type=int, default=600)
    ap.add_argument("--p_pref", type=float, default=0.7, help="Amendment 1: prob a level-1 partner is drawn from the type-s preferred set of 5")
    ap.add_argument("--val2", action="store_true", help="also write an extra selection world seed+2000 to seed{S}/val2")
    ap.add_argument("--n_u", type=int, default=600); ap.add_argument("--n_e", type=int, default=300)
    return ap


def build(a, seed):
    w = World(a, seed)
    w.build_streams(); w.build_tests(); w.build_U_E()
    return w


def main():
    a = make_parser().parse_args()
    a.ks = [int(x) for x in a.ks.split(",")]
    for S in [int(x) for x in a.seeds.split(",")]:
        t0 = time.time()
        w = build(a, S)
        d = os.path.join(a.out_root, f"seed{S}")
        w.write(d, a.stats_only)
        if a.val2:
            build(a, S + 2000).write(os.path.join(d, "val2"), a.stats_only)
        if not a.no_val:
            build(a, S + a.val_offset).write(os.path.join(d, "val"), a.stats_only)
        print(f"seed {S} done in {time.time()-t0:.1f}s -> {d}")
    with open(os.path.join(a.out_root, "knobs.json"), "w") as f:
        json.dump(vars(a), f, indent=1)


if __name__ == "__main__":
    main()
