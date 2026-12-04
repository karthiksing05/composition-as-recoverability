"""E68 WEAVE reference systems (PLAN_R15: References, Scoring). Build-only; pure python + numpy.

usage: python e68_refs.py --data experiments/results/e66/data/seed1 --seed 1 [--systems W0,W1,...] [--out_dir results/e68]
Systems (file stem -> name): W0, W1, W2, W3, W3c, W4, W6, Sstar (S*), Sstar-oracle (S*-oracle), Snoabs (S-noabs).
Every reference sees only the token lists of the stream (P1, P2, P3 in order) and learns online (observe -> finalize).
Fields "level", "unit", "phase" of the stream are NOT read. Only S*-oracle reads the generator's tables (chunks.json + constants).
Hyperparameters (S*: k_min, class threshold; W4: number of merges) are selected on <data>/val (a separate world, false chunks).
Scoring convention: the primary score of M2/M3/M3ctl/M4a is the choice among all candidates except "unitbreak";
"correct vs unitbreak" is scored separately as split "<split>_ub". Other splits use all candidates. U/E: S* family only.
Per-item records [id, k, variant, cluster(chunk id), correct(0/1)] are written for a later cluster bootstrap.
"""
import argparse, json, math, os, sys, time
from collections import Counter, defaultdict
import numpy as np

SEP = ";"
REL_ORACLE = [f"r{i}" for i in range(4)] + [f"c{i}" for i in range(4)]
CONV_ORACLE = {REL_ORACLE[i]: REL_ORACLE[(i + 4) % 8] for i in range(8)}
TEST_SPLITS = ["F0", "F2a", "Fabs", "M0", "M1", "M2", "M3", "M3ctl", "M4a", "M4b", "M4c"]
UB_SPLITS = {"M2", "M3", "M3ctl", "M4a"}
SEL_SPLITS = ["M2", "F2a", "Fabs", "M3", "M3ctl"]  # validation selection mean (S*, W4)


# ---------------------------------------------------------------------------------------------- data
def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_world(d, tests=True):
    W = {"stream": []}
    for ph in ("P1", "P2", "P3"):
        W["stream"] += [e["tokens"] for e in read_jsonl(os.path.join(d, f"{ph}.jsonl"))]  # tokens only
    W["tests"] = {}
    if tests:
        for sp in TEST_SPLITS + ["U_train", "U_test", "E"]:
            p = os.path.join(d, "tests", f"{sp}.jsonl")
            if os.path.exists(p):
                W["tests"][sp] = read_jsonl(p)
        with open(os.path.join(d, "chunks.json"), encoding="utf-8") as f:
            W["chunks"] = json.load(f)
    return W


def cluster_id(it):
    m = it.get("meta") or {}
    if "chunk" in m:
        return m["chunk"]
    if "chunks" in m:
        return "+".join(m["chunks"])
    if "held" in m:
        return m["held"]
    if "chunk" in it:
        return it["chunk"]
    return it["id"]


def choose(scores, idxs, rng):
    v = np.array([scores[i] for i in idxs], float)
    tied = [idxs[j] for j in np.where(v == v.max())[0]]
    return tied[int(rng.integers(len(tied)))] if len(tied) > 1 else tied[0]


def eval_system(sysobj, tests, seed, splits=None, max_items=None):
    """returns {split: [[id,k,variant,cluster,correct], ...]}; ub splits scored separately."""
    rng = np.random.default_rng(10_000 + seed)
    out = {}
    for sp in (splits or TEST_SPLITS):
        items = tests.get(sp, [])
        if max_items and len(items) > max_items:
            r2 = np.random.default_rng(7)
            items = [items[i] for i in sorted(r2.choice(len(items), max_items, replace=False))]
        rows, rows_ub = [], []
        for it in items:
            sc = sysobj.score_item(it, rng)
            ft = it["ftypes"]
            prim = [i for i, f in enumerate(ft) if not (sp in UB_SPLITS and f == "unitbreak")]
            c = choose(sc, prim, rng)
            rows.append([it["id"], it.get("k"), it.get("variant"), cluster_id(it), int(c == it["label"])])
            if sp in UB_SPLITS and "unitbreak" in ft:
                two = [it["label"], ft.index("unitbreak")]
                c2 = choose(sc, two, rng)
                rows_ub.append([it["id"], it.get("k"), it.get("variant"), cluster_id(it), int(c2 == it["label"])])
        out[sp] = rows
        if rows_ub:
            out[sp + "_ub"] = rows_ub
    return out


def mean_acc(res, splits):
    v = [np.mean([r[4] for r in res[s]]) for s in splits if res.get(s)]
    return float(np.mean(v)) if v else 0.0


# ---------------------------------------------------------------------------------------------- shared stream knowledge
def blocks(h1, h2):
    """greedy maximal common contiguous blocks between two halves: [(tuple, off1, off2)]"""
    u1, u2, res = [False] * len(h1), [False] * len(h2), []
    while True:
        best = (0, 0, 0)
        for i in range(len(h1)):
            if u1[i]:
                continue
            for j in range(len(h2)):
                if u2[j] or h1[i] != h2[j]:
                    continue
                l = 0
                while i + l < len(h1) and j + l < len(h2) and not u1[i + l] and not u2[j + l] and h1[i + l] == h2[j + l]:
                    l += 1
                if l > best[0]:
                    best = (l, i, j)
        l, i, j = best
        if l == 0:
            break
        for t in range(l):
            u1[i + t] = u2[j + t] = True
        res.append((tuple(h1[i:i + l]), i, j))
    return res


class StreamStats:
    """online sufficient statistics of the stream (tokens only)."""

    def __init__(self):
        self.occ = Counter()
        self.tri = Counter()          # triples (t0,t1,t2) inside one experience, no separator
        self.co = set()               # token pairs that occurred in the same experience
        self.rel_votes = Counter()    # tokens at position 1 of 3-token experiences
        self.conv_votes = Counter()   # (R, R') across ";" in 7-token experiences
        self.moves = Counter()        # surface block -> number of movements (offset changed, length>=2)
        self.n = 0
        self._seen_move = {}

    def observe(self, t):
        self.n += 1
        for x in t:
            if x != SEP:
                self.occ[x] += 1
        toks = sorted({x for x in t if x != SEP})
        for i in range(len(toks)):
            for j in range(i + 1, len(toks)):
                self.co.add((toks[i], toks[j]))
        halves = [t] if SEP not in t else [t[:t.index(SEP)], t[t.index(SEP) + 1:]]
        for h in halves:
            for i in range(len(h) - 2):
                self.tri[(h[i], h[i + 1], h[i + 2])] += 1
        if len(t) == 3:
            self.rel_votes[t[1]] += 1
        if SEP in t and len(t) == 7:
            self.conv_votes[(t[1], t[5])] += 1
        if SEP in t:
            key = tuple(t)
            h1, h2 = halves
            for b, i, j in blocks(h1, h2):
                if len(b) >= 2 and i != j:
                    self.moves[b] += 1

    # ---- derived
    def relations(self):
        return set(self.rel_votes)

    def converse(self):
        best = {}
        for (a, b), v in self.conv_votes.items():
            if a != b and v > best.get(a, (0, None))[0]:
                best[a] = (v, b)
        return {a: b for a, (v, b) in best.items() if best.get(b, (0, None))[1] == a}

    def learn_classes(self, theta, rounds=6, min_occ=3):
        """variant classes from shared contexts: iterated cosine on (side, relation, partner-class) features with the
        constraint that tokens observed together in one experience cannot be merged. Returns {token: class label}."""
        if theta is None:
            return {}
        rels = self.relations()
        ents = sorted(t for t, c in self.occ.items() if t != SEP and t not in rels and c >= min_occ)
        idx = {t: i for i, t in enumerate(ents)}
        n = len(ents)
        if n == 0:
            return {}
        win = [(idx[a], b, idx[c], v) for (a, b, c), v in self.tri.items() if b in rels and a in idx and c in idx
               for v in [v]]
        co = np.zeros((n, n), bool)
        for a, b in self.co:
            if a in idx and b in idx:
                co[idx[a], idx[b]] = co[idx[b], idx[a]] = True
        cls = np.arange(n)
        for r in range(rounds):
            fk, rows, cols, vals = {}, [], [], []
            for a, R, c, v in win:
                for w, side, p in ((a, "L", c), (c, "R", a)):
                    k = (side, R, int(cls[p]))
                    j = fk.setdefault(k, len(fk))
                    rows.append(w); cols.append(j); vals.append(v)
            X = np.zeros((n, len(fk)))
            np.add.at(X, (rows, cols), vals)
            labs = sorted(set(cls.tolist()))
            cm = {c: i for i, c in enumerate(labs)}
            ci = np.array([cm[c] for c in cls])
            Y = np.zeros((len(labs), X.shape[1]))
            np.add.at(Y, ci, (X > 0).astype(float))
            Bn = (Y > 0).astype(float)
            na = Bn.sum(1)
            g = Bn.sum(0) / max(Bn.sum(), 1.0)
            P = 1.0 - np.exp(-np.outer(na, g))
            O = Bn @ Bn.T
            E = P @ P.T
            S = (O - E) / np.sqrt(E + 1.0)  # z-like overlap of distinct (side, relation, partner-class) contexts
            C = np.zeros((len(labs), len(labs)), bool)
            ii, jj = np.where(co)
            C[ci[ii], ci[jj]] = True
            S[C] = -1e9
            np.fill_diagonal(S, -1e9)
            best = S.argmax(1)
            merged = []
            for a in range(len(labs)):
                b = int(best[a])
                if a < b and best[b] == a and S[a, b] >= theta:
                    merged.append((a, b))
            if not merged:
                break
            for a, b in merged:
                cls[ci == b] = labs[a]
        by = defaultdict(list)
        for i, t in enumerate(ents):
            by[int(cls[i])].append(t)
        out = {}
        for c, ms in by.items():
            if len(ms) > 1:
                for t in ms:
                    out[t] = f"C{c}"
        return out


# ---------------------------------------------------------------------------------------------- weak references
class W0:
    name = "W0"

    def __init__(self, hp=None):
        self.s = set()

    def observe(self, t):
        self.s.add(tuple(t))

    def finalize(self, **kw):
        pass

    def score_item(self, it, rng):
        p = tuple(it["prefix"])
        return [1.0 if (p + tuple(c)) in self.s or tuple(c) in self.s else 0.0 for c in it["cands"]]


class _Rel:
    """relation vocabulary and converse words learned from the stream (W1/W2/W4 need them)."""

    def __init__(self):
        self.st = StreamStats()

    def observe(self, t):
        self.st.observe(t)

    def finalize(self, **kw):
        self.rels = self.st.relations()
        self.conv = self.st.converse()


class W1(_Rel):
    name = "W1"

    def score_item(self, it, rng):
        if not it["prefix"]:
            return [0.0] * len(it["cands"])
        stmt = it["prefix"][:-1]
        return [float(sum(1 for x, y in zip(c, stmt) if x == y)) for c in it["cands"]]


class W2(_Rel):
    name = "W2"

    def score_item(self, it, rng):
        if not it["prefix"]:
            return [0.0] * len(it["cands"])
        stmt = it["prefix"][:-1]
        i = next((i for i, t in enumerate(stmt) if t in self.rels), None)
        if i is None:
            return [0.0] * len(it["cands"])
        pred = stmt[i + 1:] + [self.conv.get(stmt[i], stmt[i])] + stmt[:i]
        return [float(sum(1 for x, y in zip(c, pred) if x == y)) for c in it["cands"]]


class W6:
    """seen-trigram rule: most trigrams (any offset, over prefix+candidate) that occurred in the stream."""
    name = "W6"

    def __init__(self, hp=None):
        self.tri = set()

    def observe(self, t):
        for i in range(len(t) - 2):
            self.tri.add((t[i], t[i + 1], t[i + 2]))

    def finalize(self, **kw):
        pass

    def score_item(self, it, rng):
        out = []
        for c in it["cands"]:
            q = list(it["prefix"]) + list(c)
            out.append(float(sum(1 for i in range(len(q) - 2) if (q[i], q[i + 1], q[i + 2]) in self.tri)))
        return out


# ---- Kneser-Ney (interpolated, order-wise discount D = n1/(n1+2 n2)); no external dependency
class KN:
    def __init__(self, order=5):
        self.N = order

    def fit(self, seqs):
        N = self.N
        BOS, EOS = "<s>", "</s>"
        raw = [Counter() for _ in range(N + 1)]
        V = set()
        for s in seqs:
            q = [BOS] * (N - 1) + list(s) + [EOS]
            for x in s:
                V.add(x)
            for i in range(N - 1, len(q)):
                for n in range(1, N + 1):
                    raw[n][tuple(q[i - n + 1:i + 1])] += 1
        self.V = len(V) + 2
        cnt = [None] * (N + 1)
        cnt[N] = raw[N]
        for n in range(1, N):
            c = Counter()
            for g, v in raw[n + 1].items():
                c[g[1:]] += 1
            for g, v in raw[n].items():
                if g[0] == BOS:
                    c[g] = v
            cnt[n] = c
        self.D, self.ctx = [0] * (N + 1), [None] * (N + 1)
        for n in range(1, N + 1):
            n1 = sum(1 for v in cnt[n].values() if v == 1)
            n2 = sum(1 for v in cnt[n].values() if v == 2)
            self.D[n] = max(n1 / (n1 + 2 * n2), 0.1) if n1 + 2 * n2 > 0 else 0.5
            tot, n1p = Counter(), Counter()
            for g, v in cnt[n].items():
                tot[g[:-1]] += v
                n1p[g[:-1]] += 1
            self.ctx[n] = (tot, n1p)
        self.cnt = cnt
        self.cache = {}

    def prob(self, h, w, n=None):
        n = n or self.N
        key = (h, w, n)
        r = self.cache.get(key)
        if r is not None:
            return r
        h = h[len(h) - (n - 1):] if n > 1 else ()
        if n == 1:
            tot, n1p = self.ctx[1]
            t, k = tot.get((), 0), n1p.get((), 0)
            low = 1.0 / self.V
            if t == 0:
                p = low
            else:
                p = max(self.cnt[1].get((w,), 0) - self.D[1], 0) / t + self.D[1] * k / t * low
        else:
            low = self.prob(h[1:], w, n - 1)
            tot, n1p = self.ctx[n]
            t = tot.get(h, 0)
            if t == 0:
                p = low
            else:
                k = n1p[h]
                p = max(self.cnt[n].get(h + (w,), 0) - self.D[n], 0) / t + self.D[n] * k / t * low
        if len(self.cache) < 3_000_000:
            self.cache[(h, w, n)] = p
        return p

    def logp(self, prefix, cand):
        q = ["<s>"] * (self.N - 1) + list(prefix)
        s = 0.0
        for w in list(cand) + ["</s>"]:
            s += math.log(self.prob(tuple(q[-(self.N - 1):]), w))
            q.append(w)
        return s


class W3:
    name = "W3"

    def __init__(self, hp=None):
        self.seqs = []

    def observe(self, t):
        self.seqs.append(list(t))

    def finalize(self, **kw):
        self.kn = KN(5)
        self.kn.fit(self.seqs)

    def score_item(self, it, rng):
        return [self.kn.logp(it["prefix"], c) for c in it["cands"]]


class W3c:
    """class-based 5-gram: KN over variant-class sequences + P(token | class). Classes from shared contexts (theta from S* selection)."""
    name = "W3c"

    def __init__(self, hp=None):
        self.hp = hp or {}
        self.seqs = []
        self.st = StreamStats()

    def observe(self, t):
        self.seqs.append(list(t))
        self.st.observe(t)

    def finalize(self, **kw):
        cm = self.st.learn_classes(self.hp.get("theta"))
        self.cm = cm
        rels = self.st.relations()
        occ = self.st.occ

        def cl(t):
            if t == SEP or t in rels:
                return t
            if t in cm:
                return cm[t]
            return t if occ.get(t, 0) >= 3 else "RARE"
        self.cl = cl
        self.kn = KN(5)
        self.kn.fit([[cl(x) for x in s] for s in self.seqs])
        ccount, self.csize = Counter(), Counter()
        for t, c in occ.items():
            ccount[cl(t)] += c
            self.csize[cl(t)] += 1
        self.ccount = ccount

    def emit(self, w):
        c = self.cl(w)
        if c == w:
            return 1.0
        return (self.st.occ.get(w, 0) + 0.5) / (self.ccount.get(c, 0) + 0.5 * (self.csize.get(c, 0) + 1))

    def score_item(self, it, rng):
        pre = [self.cl(x) for x in it["prefix"]]
        return [self.kn.logp(pre, [self.cl(x) for x in c]) + sum(math.log(self.emit(x)) for x in c) for c in it["cands"]]


# ---- W4: BPE merges on the stream + unit swap
class W4:
    name = "W4"
    MERGE_GRID = [0, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]

    def __init__(self, hp=None):
        self.hp = hp or {}
        self.seqs = Counter()
        self.rel = _Rel()

    def observe(self, t):
        self.seqs[tuple(t)] += 1
        self.rel.observe(t)

    def learn_merges(self, nmax):
        words = [(list(s), c) for s, c in self.seqs.items()]
        words = [[list((x,) for x in s), c] for s, c in words]
        pc, where = Counter(), defaultdict(set)
        for wi, (s, c) in enumerate(words):
            for i in range(len(s) - 1):
                if s[i][0] == SEP or s[i + 1][0] == SEP:
                    continue
                p = (s[i], s[i + 1])
                pc[p] += c
                where[p].add(wi)
        merges = []
        while len(merges) < nmax and pc:
            p, cnt = max(pc.items(), key=lambda kv: (kv[1], kv[0]))
            if cnt < 2:
                break
            merges.append(p)
            m = p[0] + p[1]
            for wi in list(where[p]):
                s, c = words[wi]
                # remove old pair counts
                for i in range(len(s) - 1):
                    if s[i][0] == SEP or s[i + 1][0] == SEP:
                        continue
                    q = (s[i], s[i + 1])
                    pc[q] -= c
                    if pc[q] <= 0:
                        del pc[q]
                new, i = [], 0
                while i < len(s):
                    if i < len(s) - 1 and s[i] == p[0] and s[i + 1] == p[1]:
                        new.append(m); i += 2
                    else:
                        new.append(s[i]); i += 1
                words[wi][0] = new
                for i in range(len(new) - 1):
                    if new[i][0] == SEP or new[i + 1][0] == SEP:
                        continue
                    q = (new[i], new[i + 1])
                    pc[q] += c
                    where[q].add(wi)
            where.pop(p, None)
        return merges

    def finalize(self, **kw):
        self.rel.finalize()
        self.rels, self.conv = self.rel.rels, self.rel.conv
        self.all_merges = self.learn_merges(max(self.MERGE_GRID))
        self.set_n(self.hp.get("n_merges", 200))

    def set_n(self, n):
        self.n = n
        self.rank = {p: i for i, p in enumerate(self.all_merges[:n])}

    def seg(self, toks):
        s = [(t,) for t in toks]
        while True:
            best, bi = None, -1
            for i in range(len(s) - 1):
                r = self.rank.get((s[i], s[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                return s
            s = s[:bi] + [s[bi] + s[bi + 1]] + s[bi + 2:]

    @staticmethod
    def has(c, unit):
        L = len(unit)
        return any(tuple(c[i:i + L]) == unit for i in range(len(c) - L + 1))

    def score_item(self, it, rng):
        if not it["prefix"]:
            return [-float(len(self.seg(c))) for c in it["cands"]]
        stmt = it["prefix"][:-1]
        sg = self.seg(stmt)
        gen = None
        pos = 0
        for si, s in enumerate(sg):
            if len(s) == 1 and s[0] in self.rels:
                A1 = [t for x in sg[:si] for t in x]
                A2 = [t for x in sg[si + 1:] for t in x]
                gen = A2 + [self.conv.get(s[0], s[0])] + A1
                break
        units = [s for s in sg if len(s) > 1]
        out = []
        for c in it["cands"]:
            sc = (100.0 if gen is not None and list(c) == gen else 0.0) + sum(1 for u in units if self.has(c, u))
            out.append(sc)
        return out


# ---------------------------------------------------------------------------------------------- S*, S*-oracle, S-noabs
INF = float("inf")


class SStar:
    def __init__(self, mode="learned", chunks=None, seed=0):
        self.mode = mode  # learned | oracle | noabs
        self.name = {"learned": "S*", "oracle": "S*-oracle", "noabs": "S-noabs"}[mode]
        self.st = StreamStats()
        self.chunks = chunks
        self.hp = {}
        self._cls_cache = {}
        self.sub_left = {}

    def observe(self, t):
        if self.mode != "oracle":
            self.st.observe(t)

    # ---- learned knowledge
    def finalize(self, k_min=2, theta=None, **kw):
        self.hp = dict(k_min=k_min, theta=theta)
        if self.mode == "oracle":
            self.rels, self.conv = set(REL_ORACLE), dict(CONV_ORACLE)
            self.cmap = None
            self.lib = {tuple(self.cls(t) for t in c["toks"]) for c in (self.chunks["old"] + self.chunks["new"])}
            return
        self.rels, self.conv = self.st.relations(), self.st.converse()
        if theta not in self._cls_cache:
            self._cls_cache[theta] = self.st.learn_classes(theta)
        self.cmap = self._cls_cache[theta]
        lib = Counter()
        for b, v in self.st.moves.items():
            lib[tuple(self.cls(t) for t in b)] += v
        self.lib = set() if self.mode == "noabs" else {b for b, v in lib.items() if v >= k_min}

    def cls(self, t):
        if self.cmap is None:  # oracle: variant = last letter of an entity token
            return t[:-1] if (t[0] in "eh" and len(t) > 2) else t
        return self.cmap.get(t, t)

    # ---- parsing
    def parse(self, toks, rng):
        """top-level parse: returns (m, cost, strict). Args = entity | library unit | composite (entity|arg R arg, not both entities)
        with cost 1 per non-library composite; top = any two args. Falls back to a random plausible split."""
        n = len(toks)
        rel = [t in self.rels for t in toks]
        key = [self.cls(t) for t in toks]
        memo = {}

        def arg(i, j):
            r = memo.get((i, j))
            if r is not None:
                return r
            if j - i == 1:
                v = INF if rel[i] or toks[i] == SEP else 0.0
            elif tuple(key[i:j]) in self.lib:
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
        if opts:
            best = min(o[0] for o in opts)
            ms = [m for c, m in opts if c == best]
            return ms[int(rng.integers(len(ms)))] if len(ms) > 1 else ms[0], best, True
        ms = [m for m in range(1, n - 1) if rel[m] and m % 2 == 1 and (n - m - 1) % 2 == 1 and not rel[m - 1] and not rel[m + 1]]
        if not ms:
            return None, INF, False
        return ms[int(rng.integers(len(ms)))], INF, False

    def cost_only(self, toks):
        class _R:
            def integers(self, k):
                return 0
        m, c, ok = self.parse(toks, _R())
        return c

    def generate(self, stmt, rng):
        m, c, ok = self.parse(stmt, rng)
        if m is None:
            return None
        return stmt[m + 1:] + [self.conv.get(stmt[m], stmt[m])] + stmt[:m]

    def score_item(self, it, rng):
        cands = it["cands"]
        if not it["prefix"]:
            costs = [self.cost_only(list(c)) for c in cands]
            return [-x if x < INF else -1e6 for x in costs]
        stmt = it["prefix"][:-1]
        g = self.generate(stmt, rng)
        if g is None:
            return [0.0] * len(cands)
        out = []
        for c in cands:
            if list(c) == g:
                out.append(10.0)
            else:
                out.append(sum(1 for x, y in zip(c, g) if x == y) / max(len(g), 1))
        return out

    # ---- strong form: U (fixed reader) and E (one-role edit)
    def fit_U(self, U_train, rng):
        votes = defaultdict(lambda: [0, 0])
        for it in U_train:
            for st, sub in ((it["stmt"], it["stmt_subject"]), (it["para"], it["para_subject"])):
                m, c, ok = self.parse(st, rng)
                if m is None:
                    continue
                votes[st[m]][0 if sub == [0, m] else 1] += 1
        self.sub_left = {r: v[0] >= v[1] for r, v in votes.items()}

    def _read(self, toks, rng):
        m, c, ok = self.parse(toks, rng)
        if m is None:
            return None
        L, R = [0, m], [m + 1, len(toks)]
        unit = L if (L[1] - L[0]) >= (R[1] - R[0]) else R
        subj = L if self.sub_left.get(toks[m], True) else R
        return unit, subj

    def score_U(self, items, rng):
        rows = []
        for it in items:
            a, b = self._read(it["stmt"], rng), self._read(it["para"], rng)
            ok = a is not None and b is not None and a[0] == it["stmt_unit"] and b[0] == it["para_unit"] \
                and a[1] == it["stmt_subject"] and b[1] == it["para_subject"]
            rows.append([it["id"], it.get("k"), "U", it.get("chunk", it["id"]), int(ok)])
        return rows

    def score_E(self, items, rng):
        rows = []
        for it in items:
            st = list(it["base_stmt"])
            m, c, ok = self.parse(st, rng)
            pick = None
            if m is not None:
                A1, A2 = st[:m], st[m + 1:]
                src = list(it["source_unit"])
                if len(A1) >= len(A2):
                    A1 = src
                else:
                    A2 = src
                gen = A2 + [self.conv.get(st[m], st[m])] + A1
                for i, cnd in enumerate(it["cands"]):
                    if list(cnd) == gen:
                        pick = i
                        break
            if pick is None:
                pick = int(rng.integers(len(it["cands"])))
            rows.append([it["id"], it.get("k"), "E", it["id"], int(pick == it["label"])])
        return rows


# ---------------------------------------------------------------------------------------------- selection + run
def stream_pass(sysobj, stream):
    for t in stream:
        sysobj.observe(t)


def select_hp(val_dir, seed, log):
    W = load_world(val_dir)
    hp = {}
    rngs = {}
    # S*: k_min x class threshold on validation world (false chunks present)
    s = SStar("learned")
    stream_pass(s, W["stream"])
    best = None
    grid = []
    for theta in (None, 12.0, 8.0, 5.0, 3.0):
        tb = None
        for kmin in (1, 2, 3, 4, 6, 8):
            s.finalize(k_min=kmin, theta=theta)
            res = eval_system(s, W["tests"], seed, SEL_SPLITS, max_items=300)
            sc = mean_acc(res, SEL_SPLITS)
            grid.append(dict(theta=theta, k_min=kmin, score=round(sc, 4)))
            if tb is None or sc >= tb[0] - 1e-12:  # ties within a theta: larger k_min
                tb = (sc, dict(theta=theta, k_min=kmin))
        if best is None or tb[0] > best[0] + 1e-12:  # across thetas: strict gain over "no classes"
            best = tb
    hp["S*"] = best[1]
    hp["S*_grid"] = grid
    log(f"val S* best {best}")
    # W4 number of merges
    w4 = W4()
    stream_pass(w4, W["stream"])
    w4.finalize()
    best4 = None
    g4 = []
    for n in W4.MERGE_GRID:
        w4.set_n(n)
        res = eval_system(w4, W["tests"], seed, SEL_SPLITS, max_items=300)
        sc = mean_acc(res, SEL_SPLITS)
        g4.append(dict(n_merges=n, score=round(sc, 4)))
        if best4 is None or sc > best4[0] + 1e-12:
            best4 = (sc, n)
    hp["W4"] = dict(n_merges=best4[1], merges_learned_val=len(w4.all_merges))
    hp["W4_grid"] = g4
    log(f"val W4 best {best4}")
    return hp


def make_system(name, hp, chunks):
    if name in ("W0", "W6", "W3"):
        return {"W0": W0, "W6": W6, "W3": W3}[name]()
    if name == "W1":
        return W1()
    if name == "W2":
        return W2()
    if name == "W3c":
        return W3c(hp=hp["S*"])
    if name == "W4":
        return W4(hp=hp["W4"])
    if name == "Sstar":
        return SStar("learned")
    if name == "Sstar-oracle":
        return SStar("oracle", chunks=chunks)
    if name == "Snoabs":
        return SStar("noabs")
    raise ValueError(name)


def summarize(res):
    agg = {}
    for sp, rows in res.items():
        a = {"all": [float(np.mean([r[4] for r in rows])), len(rows)]}
        cells = defaultdict(list)
        for r in rows:
            if r[1] is not None or (r[2] is not None):
                cells[f"k{r[1]}_{r[2]}"].append(r[4])
        for c, v in cells.items():
            a[c] = [float(np.mean(v)), len(v)]
        agg[sp] = a
    return agg


def run_system(name, hp, W, seed, out_dir, log):
    t0 = time.time()
    s = make_system(name, hp, W.get("chunks"))
    stream_pass(s, W["stream"])
    t1 = time.time()
    if name in ("Sstar", "Sstar-oracle", "Snoabs"):
        s.finalize(**hp["S*"])
    else:
        s.finalize()
    t2 = time.time()
    res = eval_system(s, W["tests"], seed)
    if isinstance(s, SStar):
        rng = np.random.default_rng(20_000 + seed)
        s.fit_U(W["tests"].get("U_train", []), rng)
        res["U"] = s.score_U(W["tests"].get("U_test", []), rng)
        res["E"] = s.score_E(W["tests"].get("E", []), rng)
    t3 = time.time()
    extra = {}
    if isinstance(s, W4):
        extra = dict(n_merges_used=min(s.n, len(s.all_merges)), merges_learned=len(s.all_merges))
    if isinstance(s, SStar) and s.mode != "oracle":
        extra = dict(n_units=len(s.lib), n_class_tokens=len(s.cmap or {}), n_conv=len(s.conv))
        # diagnostic only (uses token names = truth): fraction of entity types whose two variants form exactly one learned class
        cm = s.cmap or {}
        size = Counter(cm.values())
        types = sorted({t[:-1] for t in s.st.occ if t[0] == "e" and len(t) > 2 and t[:-1] + "a" in s.st.occ and t[:-1] + "b" in s.st.occ})
        ok = sum(1 for t in types if t + "a" in cm and cm.get(t + "a") == cm.get(t + "b") and size[cm[t + "a"]] == 2)
        extra.update(class_pair_exact=ok / max(len(types), 1), n_types=len(types))
    out = dict(system=name, seed=seed, selection_world=hp.get("_selection_world"), hp=hp.get(name, hp.get("S*") if name.startswith("S") else {}), extra=extra,
               runtime=dict(observe=t1 - t0, finalize=t2 - t1, score=t3 - t2, total=t3 - t0),
               aggregate=summarize(res), items=res)
    with open(os.path.join(out_dir, f"{name}_seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)
    log(f"{name} seed{seed} done in {t3 - t0:.1f}s (observe {t1 - t0:.1f}, finalize {t2 - t1:.1f}, score {t3 - t2:.1f})")
    return out


ALL = ["W0", "W1", "W2", "W3", "W3c", "W4", "W6", "Sstar", "Snoabs", "Sstar-oracle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--val", default=None, help="validation world dir (default <data>/val)")
    ap.add_argument("--systems", default=",".join(ALL))
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results/e68"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    T0 = time.time()

    def log(m):
        print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)
    names = a.systems.split(",")
    hp = select_hp(a.val or os.path.join(a.data, "val"), a.seed, log) if any(n in names for n in ("W3c", "W4", "Sstar", "Snoabs", "Sstar-oracle")) else {}
    hp.setdefault("S*", dict(theta=None, k_min=2))
    hp.setdefault("W4", dict(n_merges=200))
    hp["_selection_world"] = a.val or os.path.join(a.data, "val")
    with open(os.path.join(a.out_dir, f"hp_seed{a.seed}.json"), "w") as f:
        json.dump(hp, f, indent=1)
    W = load_world(a.data)
    log(f"loaded stream {len(W['stream'])} experiences")
    for n in names:
        run_system(n, hp, W, a.seed, a.out_dir, log)
    log("all done")


if __name__ == "__main__":
    main()
