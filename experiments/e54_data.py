"""E54 PARTS-BACK, stage 0: data.  Design: notes/audit/PLAN_R11.md (commit 38a0356).  numpy only (no torch).

Parts.  Glyph parts: latent z in R^8 rendered 8x8 by the E2 generator G (e2_glyph.World, fixed seed WORLD_SEED).
Attribute bundles: 4 attributes x 8 values (4096 bundles), whitened one-hot part vector (32 dims), rendered as a 4-word span.
Splits (fixed here, independent of the run seed): P_train (V), P_single (4000 glyphs, encoder pretraining only), P_probe 64,
P_val 16, P_add 32, P_test 64, pairwise disjoint.  A P_train of V = 8 attribute bundles is built so that every value of every
attribute occurs in some training part (held-out bundles are new combinations of trained words).
Formats: L (sequential statements), S (48x48 scenes, variants fixed / moved / occ), T (12-frame streams).
Every generator returns slots in a random (L: mention) order; `fig`/`gnd` give the slot of each role by meaning.
"""
import numpy as np
from e2_glyph import World

WORLD_SEED = 54
Q = 8
NV = 8                      # values per attribute
NA = 4                      # attributes
DE = 32                     # part-code dimension (NA * NV; glyph encoder uses the same)
SPLITS = dict(single=4000, probe=64, val=16, add=32, test=64)

# ---- attribute-bundle vocabulary (statement tokens)
N_REL = 5                   # left/right, above/below, on/under, before/after, hits/is-hit-by
REL_CANON, REL_CONV = 32, 37
THE, IS, SEE, SITS, PAD, SP = 42, 43, 44, 45, 46, 47
VOCAB = 48
TLEN = 11
TEMPL = {  # patterns over 'F' (figure span), 'G' (ground span), 'R' (relation word) and filler token names
    # Amendment A1: 4 word orders per phrasing, all seen in training; the held-out item is a held-out PAIRING of a word order with a
    # relation word (WITHHELD below), every order and every relation word appearing in training with other partners.
    0: [["F", "R", "G"], ["THE", "F", "IS", "R", "G"], ["SEE", "F", "R", "G"], ["R", "G", "SITS", "F"]],   # canonical
    1: [["G", "R", "F"], ["THE", "G", "IS", "R", "F"], ["SEE", "G", "R", "F"], ["R", "F", "SITS", "G"]],   # converse (relation word R' = converse)
}
WITHHELD = {t: ((t + 3) % N_REL, (t + 4) % N_REL) for t in range(4)}   # relation indices withheld from word order t in training
FILL = dict(THE=THE, IS=IS, SEE=SEE, SITS=SITS)

CANVAS = 48
SCALES = (16, 24)
DIS = 8
NFRAMES = 12
VARIANTS = ("fixed", "moved", "occ")


def world():
    return World(WORLD_SEED)


def code_attr(vals):
    """(n, 4) integer values -> (n, 32) whitened one-hot part vector."""
    vals = np.asarray(vals)
    oh = np.zeros((len(vals), NA, NV), np.float32)
    oh[np.arange(len(vals))[:, None], np.arange(NA)[None], vals] = 1
    return ((oh - 1.0 / NV) / np.sqrt((1.0 / NV) * (1 - 1.0 / NV))).reshape(len(vals), NA * NV).astype(np.float32)


def bundle_ids(vals):
    return (np.asarray(vals) * (NV ** np.arange(NA))[None]).sum(1)


def ids_to_bundles(ids):
    return np.stack([(ids // NV ** a) % NV for a in range(NA)], 1)


def make_parts(V=8):
    """returns dict(glyph={name: z (n,8)}, attr={name: bundles (n,4)}); names train, probe, val, add, test (+ single for glyph)."""
    rng = np.random.default_rng(54_000 + V)
    gl = {"train": rng.normal(size=(V, Q))}
    for k in ("single", "probe", "val", "add", "test"):
        gl[k] = rng.normal(size=(SPLITS[k], Q))
    # attribute bundles: first 8 rows are per-attribute permutations (every value appears), the rest random distinct
    perm = np.stack([rng.permutation(NV) for _ in range(NA)], 1)          # (8, 4)
    train = list(map(tuple, perm[:min(V, NV)]))
    used = set(bundle_ids(np.array(train)).tolist())
    while len(train) < V:
        b = tuple(rng.integers(0, NV, NA)); i = int(bundle_ids(np.array([b]))[0])
        if i not in used:
            used.add(i); train.append(b)
    at = {"train": np.array(train)}
    rest = rng.permutation(np.array([i for i in range(NV ** NA) if i not in used]))
    o = 0
    for k in ("probe", "val", "add", "test"):
        at[k] = ids_to_bundles(rest[o:o + SPLITS[k]]); o += SPLITS[k]
    return dict(glyph=gl, attr=at)


def split_pairs(V, seed=54):
    """ordered pairs i != j of P_train; 20% withheld (fixed)."""
    pr = [(i, j) for i in range(V) for j in range(V) if i != j]
    r = np.random.default_rng(54_100 + V)
    w = np.zeros(len(pr), bool); w[r.choice(len(pr), int(round(0.2 * len(pr))), replace=False)] = True
    pr = np.array(pr)
    return pr[~w], pr[w]


# ------------------------------------------------------------------ L
def gen_L(rng, fv, gv, phr=None, held=False):
    """fv, gv: (n, 4) figure / ground bundles.  phr (n,) 0 canonical / 1 converse (random if None); held -> held-out (word order, relation word) pairings (Amendment A1).
    returns dict with tok (n, 11), tok_masked, span (n, 2, 11) (rows in mention order, mean pooling), fig/gnd slot (mention order),
    first/second values, rel, phr, tmpl."""
    n = len(fv)
    phr = rng.integers(0, 2, n) if phr is None else np.broadcast_to(np.asarray(phr), (n,)).copy()
    rel = np.zeros(n, np.int64)
    tok = np.full((n, TLEN), PAD, np.int64); tokm = tok.copy()
    span = np.zeros((n, 2, TLEN), np.float32)
    fig = np.zeros(n, np.int64); tm = np.zeros(n, np.int64)
    for i in range(n):
        pats = TEMPL[int(phr[i])]
        t = int(rng.integers(0, len(pats))); tm[i] = t
        wh = WITHHELD[t]
        ok = [r for r in range(N_REL) if (r in wh) == bool(held)]      # held: only the withheld (word order, relation) pairings; else only the seen ones
        rel[i] = ok[int(rng.integers(0, len(ok)))]
        pos, ns = 0, 0
        for el in pats[t]:
            if el in ("F", "G"):
                v = fv[i] if el == "F" else gv[i]
                tok[i, pos:pos + NA] = np.arange(NA) * NV + v; tokm[i, pos:pos + NA] = SP
                span[i, ns, pos:pos + NA] = 1.0 / NA
                if el == "F":
                    fig[i] = ns
                ns += 1; pos += NA
            elif el == "R":
                w = (REL_CANON if phr[i] == 0 else REL_CONV) + rel[i]
                tok[i, pos] = tokm[i, pos] = w; pos += 1
            else:
                tok[i, pos] = tokm[i, pos] = FILL[el]; pos += 1
    gnd = 1 - fig
    first = np.where(fig[:, None] == 0, fv, gv); second = np.where(fig[:, None] == 0, gv, fv)
    return dict(fmt="L", n=n, tok=tok, tokm=tokm, span=span, fig=fig, gnd=gnd, fvals=fv, gvals=gv, first=first, second=second,
                rel=rel, phr=phr, tmpl=tm, held=np.full(n, held))


# ------------------------------------------------------------------ S
def _overlap(a, sa, b, sb):
    w = np.minimum(a[:, 0] + sa, b[:, 0] + sb) - np.maximum(a[:, 0], b[:, 0])
    h = np.minimum(a[:, 1] + sa, b[:, 1] + sb) - np.maximum(a[:, 1], b[:, 1])
    return np.maximum(w, 0) * np.maximum(h, 0)


def layouts(rng, n, variant):
    """scale / corner of figure (f), ground (g), distractor (d); rejection sampling, vectorised."""
    out = []; got = 0
    while got < n:
        m = 4 * n + 256
        sf = rng.choice(SCALES, m); sg = rng.choice(SCALES, m)
        if variant == "fixed":   # figure in the left half, ground in the right half
            pf = np.stack([rng.integers(0, 24 - sf + 1), rng.integers(0, CANVAS - sf + 1)], 1)
            pg = np.stack([24 + rng.integers(0, 24 - sg + 1), rng.integers(0, CANVAS - sg + 1)], 1)
        else:
            pf = np.stack([rng.integers(0, CANVAS - sf + 1), rng.integers(0, CANVAS - sf + 1)], 1)
            pg = np.stack([rng.integers(0, CANVAS - sg + 1), rng.integers(0, CANVAS - sg + 1)], 1)
        pd = rng.integers(0, CANVAS - DIS + 1, (m, 2))
        ov = _overlap(pf, sf, pg, sg) / np.minimum(sf, sg) ** 2
        okd = (_overlap(pd, DIS, pf, sf) == 0) & (_overlap(pd, DIS, pg, sg) == 0)
        if variant == "occ":
            ok = (ov >= 0.2) & (ov <= 0.4) & okd
        else:
            ok = (ov == 0) & okd
            if variant == "moved":   # figure = the left one (centre x), clearly separated
                dc = (pf[:, 0] + sf / 2) - (pg[:, 0] + sg / 2)
                ok &= (np.abs(dc) >= 4)
                # relabel so the figure is the left glyph
                swap = dc > 0
                pf2 = np.where(swap[:, None], pg, pf); pg2 = np.where(swap[:, None], pf, pg)
                sf2 = np.where(swap, sg, sf); sg2 = np.where(swap, sf, sg)
                pf, pg, sf, sg = pf2, pg2, sf2, sg2
        out.append(np.concatenate([sf[ok, None], sg[ok, None], pf[ok], pg[ok], pd[ok]], 1)); got += int(ok.sum())
    return np.concatenate(out)[:n]


def gen_S(rng, W, zf, zg, variant, zd=None):
    """scenes: figure glyph zf, ground glyph zg, one distractor (fresh z).  Figure paints last (on top).
    returns canvas (n,48,48), crops (n,3,8,8), cmask (n,3,8,8), feat (n,3,4), slots in random order, fig/gnd slot, fig_left."""
    n = len(zf)
    L = layouts(rng, n, variant)
    zd = rng.normal(size=(n, Q)) if zd is None else zd
    gf, gg, gd = W.glyph(zf), W.glyph(zg), W.glyph(zd)
    flip = rng.random(n) < 0.5 if variant == "occ" else np.zeros(n, bool)   # occ: figure identity is a coin flip vs layout
    canvas = np.zeros((n, CANVAS, CANVAS), np.float32)
    crops = np.zeros((n, 3, 8, 8), np.float32); cmask = np.ones((n, 3, 8, 8), np.float32); feat = np.zeros((n, 3, 4), np.float32)
    perm = np.stack([rng.permutation(3) for _ in range(n)])          # slot s holds object perm[s] (0 fig, 1 gnd, 2 dis)
    fig = np.zeros(n, np.int64); gnd = np.zeros(n, np.int64); figleft = np.zeros(n, bool)
    objs = []
    for i in range(n):
        sf, sg = int(L[i, 0]), int(L[i, 1]); pf, pg, pd = L[i, 2:4], L[i, 4:6], L[i, 6:8]
        if flip[i]:   # swap which glyph sits at which layout position, so layout carries no role
            sf, sg, pf, pg = sg, sf, pg, pf
        cv = np.zeros((CANVAS, CANVAS), np.float32)
        def paint(g, s, p):
            cv[p[1]:p[1] + s, p[0]:p[0] + s] = np.kron(g, np.ones((s // 8, s // 8), np.float32))
        paint(gd[i], DIS, pd); paint(gg[i], sg, pg); paint(gf[i], sf, pf)      # figure last = on top
        canvas[i] = cv
        # object boxes: (scale, corner); the figure box is the one painted last
        objs_i = [(sf, pf), (sg, pg), (DIS, pd)]
        vis = np.ones((CANVAS, CANVAS), bool)
        for o in (0, 1, 2):
            s, p = objs_i[o]
            f = s // 8
            m = np.ones((s, s), bool)
            if o == 1:   # ground: pixels covered by the figure box
                x0, y0 = max(p[0], pf[0]), max(p[1], pf[1]); x1, y1 = min(p[0] + sg, pf[0] + sf), min(p[1] + sg, pf[1] + sf)
                if x1 > x0 and y1 > y0:
                    m[y0 - p[1]:y1 - p[1], x0 - p[0]:x1 - p[0]] = False
            blk = cv[p[1]:p[1] + s, p[0]:p[0] + s].reshape(8, f, 8, f).mean((1, 3))
            mk = m.reshape(8, f, 8, f).all((1, 3)).astype(np.float32)
            slot = int(np.where(perm[i] == o)[0][0])
            crops[i, slot] = blk * mk; cmask[i, slot] = mk
            feat[i, slot] = [p[0] / CANVAS, p[1] / CANVAS, s / 24.0, m.mean()]
            if o == 0:
                fig[i] = slot
            elif o == 1:
                gnd[i] = slot
        figleft[i] = (pf[0] + sf / 2) < (pg[0] + sg / 2)
    return dict(fmt="S", n=n, variant=variant, canvas=canvas, crops=crops, cmask=cmask, feat=feat, fig=fig, gnd=gnd, figleft=figleft,
                zf=zf, zg=zg, zd=zd, layout=L, flip=flip)


def gen_T(rng, W, zf, zg):
    """12 frames: iid uniform noise except two glyph events at distinct random times; figure = the earlier event.
    The role assigner sees the two events (frame index only), in random slot order."""
    n = len(zf)
    gf, gg = W.glyph(zf), W.glyph(zg)
    frames = rng.random((n, NFRAMES, 8, 8)).astype(np.float32)
    tt = np.sort(np.stack([rng.permutation(NFRAMES)[:2] for _ in range(n)]), 1)    # earlier, later
    ev = np.zeros((n, 2, 8, 8), np.float32); feat = np.zeros((n, 2, 1), np.float32)
    fig = np.zeros(n, np.int64)
    swap = rng.random(n) < 0.5      # slot order
    for i in range(n):
        frames[i, tt[i, 0]] = gf[i]; frames[i, tt[i, 1]] = gg[i]
        a, b = (1, 0) if swap[i] else (0, 1)            # slot index of figure, ground
        ev[i, a] = gf[i]; ev[i, b] = gg[i]
        feat[i, a, 0] = tt[i, 0] / (NFRAMES - 1); feat[i, b, 0] = tt[i, 1] / (NFRAMES - 1)
        fig[i] = a
    return dict(fmt="T", n=n, frames=frames, events=ev, feat=feat, fig=fig, gnd=1 - fig, times=tt, zf=zf, zg=zg)
