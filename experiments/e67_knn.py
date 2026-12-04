"""E67 W5: kNN-LM retrieval baseline over the stream (PLAN_R15, References).  Own file; no training.
Datastore = every next-token event of P1 + P2 + P3 (the whole stream, so no forgetting): key = the last w tokens (concatenated frozen random
unit-norm token vectors, dk=32, zeros before BOS), value = the next token.  Identical keys are merged with their multiplicity.  For a
query context: the k nearest unique keys (Euclidean), weights = multiplicity x exp(-dist^2 / tau), p_knn = weighted next-token histogram;
p = (1 - eps) p_knn + eps p_unigram (eps = .1, add-one unigram of the stream).  Scored exactly like the neural systems (sum of candidate
log-probs given BOS + prefix, same rules, same items/summary files).  Six configs (w, k), tau = .5; selection on the validation world of
seed 0 by the mean of F0 / F2a / M0 / M2, ties to the smaller w.
usage: python e67_knn.py --stage selection | scored | check [--world ...]"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import e67_data as D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "e67")
CONFIGS = [dict(w=3, k=32), dict(w=5, k=32), dict(w=8, k=32), dict(w=15, k=32), dict(w=5, k=128), dict(w=15, k=128)]
TAU, EPS, DK = 0.5, 0.1, 32


class KNN:
    def __init__(self, wd, w, k, dev, seed=0):
        self.w, self.k, self.dev = w, k, dev
        g = torch.Generator().manual_seed(1234)
        E = torch.randn(D.V, DK, generator=g); E = E / E.norm(dim=1, keepdim=True); E[D.PAD] = 0
        self.E = E.to(dev)
        ctxs, tg = [], []
        for ph in ("P1", "P2", "P3"):
            X = D.load_phase(wd, ph).numpy()
            for row in X:
                n = int((row != 0).sum())
                ids = [0] * (w - 1) + row[:n].tolist()
                for t in range(n - 1):
                    ctxs.append(ids[t:t + w]); tg.append(int(row[t + 1]))
        C = torch.tensor(ctxs); T = torch.tensor(tg)
        U, inv = torch.unique(C, dim=0, return_inverse=True)
        cnt = torch.zeros(len(U), D.V)
        cnt.index_put_((inv, T), torch.ones(len(T)), accumulate=True)
        self.U = U.to(dev); self.cnt = cnt.to(dev); self.mult = cnt.sum(1).to(dev)
        self.keys = self.E[self.U].reshape(len(U), -1)
        uni = torch.bincount(T, minlength=D.V).float() + 1
        self.uni = (uni / uni.sum()).to(dev)
        self.cache = {}

    @torch.no_grad()
    def dist(self, ctx_list):
        """next-token distribution for each context (list of w-tuples of ids)."""
        need = [c for c in dict.fromkeys(ctx_list) if c not in self.cache]
        for a in range(0, len(need), 2048):
            q = torch.tensor(need[a:a + 2048], device=self.dev)
            qk = self.E[q].reshape(len(q), -1)
            d2 = torch.cdist(qk, self.keys).pow(2)
            dv, di = d2.topk(min(self.k, d2.shape[1]), dim=1, largest=False)
            wgt = self.mult[di] * torch.exp(-(dv - dv[:, :1]) / TAU)                  # shifted for stability
            p = (self.cnt[di] * (wgt / self.mult[di])[..., None]).sum(1)              # multiplicity-weighted histogram
            p = p / p.sum(1, keepdim=True)
            p = (1 - EPS) * p + EPS * self.uni
            for c, pp in zip(need[a:a + 2048], p):
                self.cache[c] = pp
        return [self.cache[c] for c in ctx_list]

    def score_items(self, items):
        res = []
        for it in items:
            sc = []
            for c in it["cands"]:
                ids, st = D.seq_tensor(it["prefix"], c, None)
                pad = [0] * (self.w - 1) + ids
                ctx = [tuple(pad[j - 1:j - 1 + self.w]) for j in range(st, len(ids))]
                ps = self.dist(ctx)
                sc.append(float(sum(torch.log(p[ids[j]]) for p, j in zip(ps, range(st, len(ids))))))
            res.append(sc)
        return res


def run(stage, cid, seed, world, dev):
    rid = f"knn_none_retrieval_c{cid}_s{seed}"
    odir = os.path.join(OUT, stage); os.makedirs(odir, exist_ok=True)
    fn = os.path.join(odir, rid + ".json")
    if os.path.exists(fn):
        print("skip", rid); return
    t0 = time.time()
    wd = D.world_dir(world)
    cfg = dict(CONFIGS[cid], tau=TAU, eps=EPS, cid=cid)
    m = KNN(wd, cfg["w"], cfg["k"], dev)
    tests = D.load_tests(wd, D.SEL_SPLITS if stage == "selection" else None)
    rows = []
    for sp, its in tests.items():
        rows += D.item_rows(its, m.score_items(its))
    splits, cells = D.summarize(rows)
    res = dict(spec=dict(stage=stage, arch="knn", emb="none", regime="retrieval", cid=cid, seed=seed, world=world), run=rid, config=cfg,
               params_trainable=0, params_total=0, datastore_unique_keys=len(m.U), wall_sec=round(time.time() - t0, 1), splits=splits, cells=cells,
               selection_score=D.selection_score(splits), world=world, gpu=torch.cuda.get_device_name(0))
    D.write_items(os.path.join(odir, rid + "_items.jsonl.gz"), rows)
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("done", rid, res["wall_sec"], "s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True); ap.add_argument("--world", default="data_final_a1/seed0/val"); ap.add_argument("--cids", default="")
    a = ap.parse_args()
    dev = "cuda"
    if a.stage in ("selection", "check"):
        for cid in ([int(x) for x in a.cids.split(",")] if a.cids else range(len(CONFIGS))):
            run(a.stage, cid, 1000, a.world, dev)
    elif a.stage == "scored":
        sel = [json.load(open(os.path.join(OUT, "selection", f"knn_none_retrieval_c{c}_s1000.json"))) for c in range(len(CONFIGS))]
        best = max(range(len(CONFIGS)), key=lambda c: (sel[c]["selection_score"], -CONFIGS[c]["w"], -c))
        print("selected cid", best, CONFIGS[best])
        for S in range(5):
            run("scored", best, S, f"data_final_a1/seed{S}", dev)


if __name__ == "__main__":
    main()
