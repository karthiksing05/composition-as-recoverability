"""E67 shared data + forced-choice scoring for the WEAVE neural harness (PLAN_R15, Systems / Tests).

Vocabulary is fixed (independent of the world): <pad>=0 <bos>=1 <eos>=2 ';'=3, r0-r3, c0-c3, e000a..e119b, h00a..h59b.
One experience = BOS + tokens + EOS (padded to TMAX).  Items (e66 format) are scored by the sum of next-token log-probs of the
candidate given BOS + prefix (candidates have equal length).  Primary rule: M2 = 4-way (unitbreak foil excluded, chance .25) and
a separate binary correct-vs-unitbreak; every other split uses all its candidates (and, where a unitbreak foil exists, the
4-way and binary scores are also recorded)."""
import json, os, gzip
import numpy as np
import torch

DATA_ROOT = "/coc/flash10/ksingara3/compositionality-theory/experiments/results/e66"
PAD, BOS, EOS = 0, 1, 2
TMAX = 16
REL = [f"r{i}" for i in range(4)] + [f"c{i}" for i in range(4)]
CONV = {REL[i]: REL[(i + 4) % 8] for i in range(8)}
CANON = set(REL[:4])
SEP = ";"
_toks = ["<pad>", "<bos>", "<eos>", SEP] + REL + [f"e{t:03d}{v}" for t in range(120) for v in "ab"] + [f"h{t:02d}{v}" for t in range(60) for v in "ab"]
VOCAB = {t: i for i, t in enumerate(_toks)}
V = len(VOCAB)
SKIP_SPLITS = ("U_train", "U_test", "E")
SEL_SPLITS = ("F0", "F2a", "M0", "M2")   # config-selection mean (PLAN_R15, Scope at registration)


def world_dir(world):
    """world = 'data_final_a1/seed3' or 'data_final_a1/seed0/val' or 'data/seed1' (relative to results/e66) or an absolute path."""
    return world if os.path.isabs(world) else os.path.join(DATA_ROOT, world)


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def enc(tokens):
    return [VOCAB[t] for t in tokens]


def load_phase(wd, ph):
    rows = read_jsonl(os.path.join(wd, f"{ph}.jsonl"))
    X = np.zeros((len(rows), TMAX), np.int64)
    for i, r in enumerate(rows):
        ids = [BOS] + enc(r["tokens"]) + [EOS]
        assert len(ids) <= TMAX, len(ids)
        X[i, :len(ids)] = ids
    return torch.tensor(X)


def load_tests(wd, splits=None):
    out = {}
    d = os.path.join(wd, "tests")
    for fn in sorted(os.listdir(d)):
        sp = fn[:-6]
        if not fn.endswith(".jsonl") or sp in SKIP_SPLITS or (splits and sp not in splits):
            continue
        out[sp] = read_jsonl(os.path.join(d, fn))
    return out


# ---------------------------------------------------------------- scoring
def seq_tensor(prefix, cand, dev):
    ids = [BOS] + enc(prefix) + enc(cand)
    return ids, 1 + len(prefix)


@torch.no_grad()
def score_items(model, items, dev, bs=1024):
    """returns list (per item) of list (per candidate) of summed candidate log-probs."""
    seqs, starts, ends, owner = [], [], [], []
    for ii, it in enumerate(items):
        for c in it["cands"]:
            ids, st = seq_tensor(it["prefix"], c, dev)
            seqs.append(ids); starts.append(st); ends.append(len(ids)); owner.append(ii)
    n = len(seqs)
    X = torch.zeros(n, TMAX, dtype=torch.long)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = torch.tensor(s)
    S, E = torch.tensor(starts), torch.tensor(ends)
    lp = torch.zeros(n)
    model.eval()
    for a in range(0, n, bs):
        x = X[a:a + bs].to(dev)
        lp[a:a + bs] = cand_logprobs(model, x, S[a:a + bs].to(dev), E[a:a + bs].to(dev)).float().cpu()
    res = [[] for _ in items]
    for i, o in enumerate(owner):
        res[o].append(float(lp[i]))
    return res


def cand_logprobs(model, x, start, end, edit=None, grad=False):
    """sum over target positions j in [start, end) of log p(x_j | x_<j); x (B,T) padded."""
    lg = model.run(x[:, :-1], edit=edit)[0]
    lsm = torch.log_softmax(lg.float(), -1)
    tgt = x[:, 1:]
    tl = lsm.gather(-1, tgt[..., None])[..., 0]
    j = torch.arange(1, x.shape[1], device=x.device)[None]
    m = ((j >= start[:, None]) & (j < end[:, None])).float()
    return (tl * m).sum(1)


def item_rows(items, scores):
    rows = []
    for it, sc in zip(items, scores):
        ft = it["ftypes"]; lab = it["label"]
        sc = np.array(sc)
        pred = int(sc.argmax())
        row = dict(id=it["id"], split=it["split"], k=it.get("k"), variant=it.get("variant"),
                   chunk=(it.get("meta") or {}).get("chunk", (it.get("meta") or {}).get("held")), pred_ftype=ft[pred])
        row["acc_all"] = int(pred == lab)
        if "unitbreak" in ft:
            keep = [i for i, f in enumerate(ft) if f != "unitbreak"]
            row["acc4"] = int(keep[int(sc[keep].argmax())] == lab)
            ub = ft.index("unitbreak")
            row["bin_unitbreak"] = int(sc[lab] > sc[ub])
        row["correct"] = row["acc4"] if it["split"] == "M2" else row["acc_all"]
        rows.append(row)
    return rows


def _agg(rows):
    d = dict(n=len(rows), acc=float(np.mean([r["correct"] for r in rows])), acc_all=float(np.mean([r["acc_all"] for r in rows])))
    if rows and "acc4" in rows[0]:
        d["acc4"] = float(np.mean([r["acc4"] for r in rows])); d["bin_unitbreak"] = float(np.mean([r["bin_unitbreak"] for r in rows]))
    pf = {}
    for r in rows:
        pf[r["pred_ftype"]] = pf.get(r["pred_ftype"], 0) + 1
    d["pred_ftype"] = pf
    return d


def summarize(rows):
    splits, cells = {}, {}
    for sp in sorted({r["split"] for r in rows}):
        rs = [r for r in rows if r["split"] == sp]
        splits[sp] = _agg(rs)
        for kv in sorted({(r["k"], r["variant"]) for r in rs}, key=str):
            sub = [r for r in rs if (r["k"], r["variant"]) == kv]
            cells[f"{sp}|k={kv[0]}|{kv[1]}"] = _agg(sub)
    return splits, cells


def selection_score(splits):
    v = [splits[s]["acc"] for s in SEL_SPLITS if s in splits]
    return float(np.mean(v)) if len(v) == len(SEL_SPLITS) else None


def write_items(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
