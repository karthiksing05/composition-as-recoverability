"""E65 (notes/audit/PLAN_R14.md): LLM-based embedders as a second reader of role-swapped relation sentences.

Items: E43 noun pool (E4.NOUNS, 305), E43 seed -> shuffle -> 165 fit / 40 val / 100 fresh, E43 pair sampling (rng consumed exactly as
e43_falsifier.run), five relations (e7_roles.PAIRS), the first NT=300 fresh pairs per relation (the pairs E56's task success uses; no
tokenizer-based drops, those belong to the answering LM's tokenizer).  Item (x figure, y ground), per relation templates canon / conv:
  q = canon(x, y)   A = conv(x, y) (same meaning)   B = canon(y, x) (same relation word, nouns swapped)   C = conv(y, x) (same noun order,
  converse relation word).  Meaning share = share of items with cos(q,A) > max(cos(q,B), cos(q,C)).
References on the same items: bag of words (unigram count cosine) and positional (one-hot noun-by-slot + relation word cosine).
--followup runs the registered held-out relation pairs (e36_harness_lm.NEW) instead of the five training relations.
"""
import argparse, json, os, re
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as Fn
import e4_pretrained as E
import e43_falsifier as F
from e7_roles import PAIRS

TASK = "Retrieve semantically similar text."  # e5-mistral / gte-Qwen2 symmetric-similarity (STS) task instruction
FMT = "Instruct: {task}\nQuery: {q}"
NEW = {"atop": ("a {x} atop a {y}", "a {y} beneath a {x}"), "within": ("a {x} within a {y}", "a {y} holding a {x}"),
       "struck": ("a {x} struck a {y}", "a {y} was struck by a {x}"), "higher": ("a {x} higher than a {y}", "a {y} lower than a {x}")}


def fresh_pairs(seed, rels):
    """Replicates the rng consumption of e43_falsifier.run (nouns, then per relation: fit, val, fresh samples, demo nouns, demo order)."""
    rng = np.random.default_rng(seed)
    nouns = list(dict.fromkeys(E.NOUNS)); rng.shuffle(nouns)
    fit_n, val_n, fr_n = nouns[:E.N_FIT], nouns[E.N_FIT:E.N_FIT + E.N_VAL], nouns[E.N_FIT + E.N_VAL:E.N_FIT + E.N_VAL + E.N_FRESH]
    out = {}
    for rel in PAIRS:  # all five training relations consume rng, in order
        def sample(ns, k):
            prs = [(x, y) for x in ns for y in ns if x != y]
            return [prs[i] for i in rng.choice(len(prs), min(k, len(prs)), replace=False)]
        sample(fit_n, 3000); sample(val_n, 600); frp = sample(fr_n, 1000)
        rng.choice(fit_n, 8, replace=False); rng.permutation(4)
        out[rel] = frp[:F.NT]
    return {r: out[r] for r in rels} if rels else out, len(nouns)


def mid(tm):
    return tm.split("}")[1].split("{")[0].strip().removesuffix(" a").strip()


def cos_dict(a, b):
    n = sum(v * v for v in a.values()) ** .5 * sum(v * v for v in b.values()) ** .5
    return sum(v * b.get(k, 0) for k, v in a.items()) / n


def build(seed, followup):
    tmpl = {r: v[:2] for r, v in NEW.items()} if followup else PAIRS
    fp, nn = fresh_pairs(seed, None)
    items = []
    for rel, (canon, conv) in tmpl.items():
        # followup relations reuse the fresh pairs of the training relation family order (atop->on, ...): use each relation's own slot
        pairs = fp[list(PAIRS)[list(tmpl).index(rel)]] if followup else fp[rel]
        for x, y in pairs:
            S = dict(q=canon.format(x=x, y=y), A=conv.format(x=x, y=y), B=canon.format(x=y, y=x), C=conv.format(x=y, y=x))
            R = dict(q=mid(canon), A=mid(conv), B=mid(canon), C=mid(conv))
            N = dict(q=(x, y), A=(y, x), B=(y, x), C=(x, y))
            items.append(dict(rel=rel, x=x, y=y, S=S, R=R, N=N))
    return items, nn


def refs(items):
    bow, pos = [], []
    for it in items:
        S, R, N = it["S"], it["R"], it["N"]
        c = {k: Counter(S[k].split()) for k in S}
        bow.append([cos_dict(c["q"], c[k]) for k in "ABC"])
        p = {k: Counter({("n1", N[k][0]): 1, ("n2", N[k][1]): 1, ("r", R[k]): 1}) for k in S}
        pos.append([cos_dict(p["q"], p[k]) for k in "ABC"])
    return np.array(bow), np.array(pos)


def share(cs):
    return float((cs[:, 0] > np.maximum(cs[:, 1], cs[:, 2])).mean())


def last_token_pool(h, am):
    if (am[:, -1].sum() == am.shape[0]):
        return h[:, -1]
    idx = am.sum(1) - 1
    return h[torch.arange(h.shape[0]), idx]


@torch.no_grad()
def embed(tok, mod, texts, dev, bs=64, maxlen=512):
    out = []
    for s in range(0, len(texts), bs):
        b = tok(texts[s:s + bs], max_length=maxlen - 1, return_attention_mask=False, padding=False, truncation=True)
        b["input_ids"] = [ids + [tok.eos_token_id] for ids in b["input_ids"]]
        b = tok.pad(b, padding=True, return_attention_mask=True, return_tensors="pt").to(dev)
        h = mod(**b, use_cache=False).last_hidden_state
        out.append(Fn.normalize(last_token_pool(h, b["attention_mask"]).float(), p=2, dim=1).cpu())
    return torch.cat(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", default="0+1+2")
    ap.add_argument("--outdir", default="results/e65")
    ap.add_argument("--followup", action="store_true")
    ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    mod = AutoModel.from_pretrained(a.model, torch_dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()
    print("instruction:", repr(FMT.format(task=TASK, q="<sentence>")), flush=True)
    os.makedirs(a.outdir, exist_ok=True)
    for seed in map(int, a.seeds.split("+")):
        items, nn = build(seed, a.followup)
        assert nn == 305, nn
        if a.small:
            items = items[::50]
        fn = os.path.join(a.outdir, f"{a.model.replace('/', '_')}{'_followup' if a.followup else ''}_s{seed}{'_small' if a.small else ''}.json")
        sents = sorted({s for it in items for s in it["S"].values()})
        E_ = embed(tok, mod, [FMT.format(task=TASK, q=s) for s in sents], "cuda")
        ix = {s: i for i, s in enumerate(sents)}
        cs = np.array([[float(E_[ix[it["S"]["q"]]] @ E_[ix[it["S"][k]]]) for k in "ABC"] for it in items])
        bow, pos = refs(items)
        rels = [it["rel"] for it in items]
        per = {}
        for r in dict.fromkeys(rels):
            m = np.array([x == r for x in rels])
            per[r] = dict(n=int(m.sum()), emb=share(cs[m]), bow=share(bow[m]), pos=share(pos[m]))
        res = dict(model=a.model, seed=seed, followup=a.followup, n=len(items), instruction=FMT.format(task=TASK, q="<sentence>"),
                   meaning_share=share(cs), bow_share=share(bow), pos_share=share(pos),
                   mean_cos=dict(qA=float(cs[:, 0].mean()), qB=float(cs[:, 1].mean()), qC=float(cs[:, 2].mean())),
                   share_B_top=float(((cs[:, 1] > cs[:, 0]) & (cs[:, 1] >= cs[:, 2])).mean()),
                   share_C_top=float(((cs[:, 2] > cs[:, 0]) & (cs[:, 2] > cs[:, 1])).mean()), per_rel=per,
                   examples=[it["S"] for it in items[:3]])
        print(seed, {k: res[k] for k in ("n", "meaning_share", "bow_share", "pos_share", "mean_cos")}, flush=True)
        with open(fn, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
