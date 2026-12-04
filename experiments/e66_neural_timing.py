"""E66 pilot: timing of one Llama-style LM (e54_train Block/RMSNorm/rope; d=320, 6 layers) as a next-token LM with frozen random tied
embeddings on WEAVE P1 of seed 0. Reports steps/s and GPU memory and the training loss only; no test accuracy, no test split is read."""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from e54_train import Block, RMSNorm, rope_tables

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="results/e66/data/seed0"); ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--bs", type=int, default=128); ap.add_argument("--d", type=int, default=320); ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--lr", type=float, default=5e-4)
a = ap.parse_args()
dev = "cuda"
exps = [json.loads(l)["tokens"] for l in open(os.path.join(a.data, "P1.jsonl"), encoding="utf-8")]
vocab = {"<pad>": 0, "<bos>": 1}
for t in exps:
    for x in t:
        vocab.setdefault(x, len(vocab))
V, T = len(vocab), 16
X = np.zeros((len(exps), T), np.int64)
for i, t in enumerate(exps):
    ids = [1] + [vocab[x] for x in t]
    X[i, :len(ids)] = ids
X = torch.tensor(X, device=dev)

class LM(nn.Module):
    def __init__(s, V, d, L, h=5):
        super().__init__()
        s.emb = nn.Parameter(torch.randn(V, d) / d ** 0.5, requires_grad=False)       # frozen random, tied to the output
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)]); s.nf = RMSNorm(d); s.hd = d // h
    def forward(s, x):
        n, T = x.shape
        cs = rope_tables(T, s.hd, x.device)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))[None, None]
        h = s.emb[x] * (s.emb.shape[1] ** 0.5)
        for b in s.blocks:
            h = b(h, mask, None, cs)
        return s.nf(h) @ s.emb.T * (s.emb.shape[1] ** 0.5)

torch.manual_seed(0)
m = LM(V, a.d, a.layers).to(dev)
npar = sum(p.numel() for p in m.parameters() if p.requires_grad)
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
torch.cuda.reset_peak_memory_stats()
g = torch.Generator(device=dev); g.manual_seed(0)
times = []
for step in range(a.steps):
    if step == 200:
        torch.cuda.synchronize(); t0 = time.time()
    idx = torch.randint(0, len(X), (a.bs,), device=dev, generator=g)
    x = X[idx]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = m(x[:, :-1])
    loss = F.cross_entropy(lg.float().reshape(-1, V), x[:, 1:].reshape(-1), ignore_index=0)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if step % 500 == 0:
        print(step, float(loss), flush=True)
torch.cuda.synchronize(); dt = time.time() - t0
res = dict(gpu=torch.cuda.get_device_name(0), params_trainable=npar, vocab=V, bs=a.bs, steps=a.steps, steps_per_s=round((a.steps - 200) / dt, 2),
           peak_gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), final_train_loss=round(float(loss), 3), torch=torch.__version__)
print(json.dumps(res))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "e66", "neural_timing.json"), "w"), indent=1)
