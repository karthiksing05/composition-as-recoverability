"""E67 single-run / worker driver: train one system (arch x embedding regime x CL regime x config) through P1 -> P2 -> P3 and score it.
usage (one run):   python e67_run.py --arch llama --emb frozen --regime plain --cid 0 --seed 0 --world data_final_a1/seed0 --stage scored
usage (worker):    python e67_run.py --manifest results/e67/manifest_scored.json --shard 0 --nshards 8
Regimes: plain (P1, P2, P3 in sequence, no replay), ewc (Fisher at each phase end, penalty to every earlier anchor), replay (earlier-phase
buffer mixed into each batch; out-of-rules upper bound).  Every phase trains for `epochs` passes over its experiences at batch 128
(steps = epochs x ceil(N/128), identical across regimes); a fresh AdamW with warmup + cosine per phase.  Stage 'selection' scores only
F0/F2a/M0/M2 (the selection mean); stage 'scored' scores every split and runs U and E.  Results: results/e67/<stage>/<run>.json (+ items)."""
import argparse, json, math, os, socket, sys, time, traceback
import numpy as np
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import e67_data as D
import e67_models as M
import e67_ue as UE

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "e67")
PHASES = ("P1", "P2", "P3")
_world_cache = {}


def run_id(s):
    return f"{s['arch']}_{s['emb']}_{s['regime']}_c{s['cid']}_s{s['seed']}"


def lr_at(step, total, base):
    warm = max(1, min(50, total // 10))
    if step < warm:
        return base * (step + 1) / warm
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))


def lm_loss(model, x, amp):
    n = int((x != D.PAD).sum(1).max())
    x = x[:, :n]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        lg = model.run(x[:, :-1])[0]
    return F.cross_entropy(lg.float().reshape(-1, D.V), x[:, 1:].reshape(-1), ignore_index=D.PAD)


def fisher(model, X, n, seed):
    """empirical diagonal Fisher from n single-experience gradients, normalised to mean 1 over all trainable parameters."""
    ps = [p for p in model.parameters() if p.requires_grad]
    Fi = [torch.zeros_like(p) for p in ps]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(X), generator=g)[:n]
    model.eval()
    with torch.backends.cudnn.flags(enabled=False):
        for i in idx.tolist():
            loss = lm_loss(model, X[i:i + 1], False)
            gr = torch.autograd.grad(loss, ps, allow_unused=True)
            for f, gg in zip(Fi, gr):
                if gg is not None:
                    f += gg.detach() ** 2
    tot = sum(float(f.sum()) for f in Fi) / n
    mean = tot / sum(p.numel() for p in ps)
    return [f / n / (mean + 1e-30) for f in Fi]


def train(model, data, cfg, regime, a, dev, seed, log, plain6=False):
    amp = a.amp
    ps = [p for p in model.parameters() if p.requires_grad]
    anchors, stores, stats = [], [], []
    for pi, name in enumerate(PHASES):
        X = data[name].to(dev); N = len(X)
        ep = a.epochs_p3 if (name == "P3" and not plain6) else a.epochs      # Amendment 2: P3 one pass (plain6 arm: 6 epochs)
        steps = ep * math.ceil(N / a.bs)
        if a.max_steps:
            steps = min(steps, a.max_steps)
        opt = torch.optim.AdamW(ps, lr=cfg["lr"], weight_decay=cfg["wd"])
        rep = torch.cat(stores) if (regime == "replay" and stores) else None
        nrep = int(round(cfg.get("replay_frac", 0) * a.bs)) if rep is not None else 0
        g = torch.Generator(device="cpu").manual_seed(seed * 10 + pi)
        order, ptr = torch.randperm(N, generator=g), 0
        model.train()
        t0 = time.time(); losses = []; pen_last = 0.0
        for step in range(steps):
            nb = a.bs - nrep
            if ptr + nb > N:
                order, ptr = torch.randperm(N, generator=g), 0
            idx = order[ptr:ptr + nb].to(dev); ptr += nb
            x = X[idx]
            if nrep:
                x = torch.cat([x, rep[torch.randint(len(rep), (nrep,), generator=g).to(dev)]])
            for gr in opt.param_groups:
                gr["lr"] = lr_at(step, steps, cfg["lr"])
            loss = lm_loss(model, x, amp)
            tot = loss
            if regime == "ewc" and anchors:
                pen = 0.0
                for Fi, th in anchors:
                    pen = pen + sum((f * (p - t) ** 2).sum() for f, p, t in zip(Fi, ps, th))
                pen = 0.5 * cfg["ewc_lambda"] * pen
                tot = loss + pen; pen_last = float(pen)
            opt.zero_grad(set_to_none=True); tot.backward()
            torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step()
            losses.append(float(loss))
            if step % 500 == 0:
                log(f"{name} step {step}/{steps} loss {float(loss):.3f} pen {pen_last:.3f}")
        torch.cuda.synchronize()
        stats.append(dict(phase=name, n_exp=N, epochs=ep, steps=steps, batch=a.bs, replay_per_batch=nrep, sec=round(time.time() - t0, 1),
                          steps_per_s=round(steps / (time.time() - t0), 2), final_loss=round(float(np.mean(losses[-50:])), 4), last_ewc_pen=pen_last))
        if pi < len(PHASES) - 1:
            if regime == "ewc":
                anchors.append((fisher(model, X, a.fisher_n, seed + pi), [p.detach().clone() for p in ps]))
            if regime == "replay":
                stores.append(X[torch.randperm(N, generator=g)[:a.buffer_cap].to(dev)].clone())
    return stats


def run_one(spec, a, dev, log=print):
    rid = run_id(spec)
    odir = os.path.join(OUT, spec["stage"]); os.makedirs(odir, exist_ok=True)
    fn = os.path.join(odir, rid + ".json")
    if os.path.exists(fn) and not a.force:
        log("skip", rid); return
    t_all = time.time()
    torch.manual_seed(spec["seed"]); np.random.seed(spec["seed"])
    wd = D.world_dir(spec["world"])
    if wd not in _world_cache:
        _world_cache[wd] = ({p: D.load_phase(wd, p) for p in PHASES}, D.load_tests(wd, D.SEL_SPLITS if spec["stage"] == "selection" else None))
    data, tests = _world_cache[wd]
    plain6 = spec["regime"] == "plain6"
    base_reg = "plain" if plain6 else spec["regime"]
    cfg = M.get_config(spec["arch"], base_reg, spec["cid"])
    model = M.build(spec["arch"], cfg, spec["emb"]).to(dev)
    npar, ntot = M.n_params(model)
    log(rid, "params", npar, "total", ntot, cfg)
    tr = train(model, data, cfg, base_reg, a, dev, spec["seed"], log, plain6)
    t_tr = time.time() - t_all; log(f"trained {t_tr:.0f}s")
    model.eval()
    t1 = time.time()
    items, rows = [], []
    for sp, its in tests.items():
        sc = D.score_items(model, its, dev)
        rows += D.item_rows(its, sc)
    splits, cells = D.summarize(rows)
    t_score = time.time() - t1; log(f"scored {t_score:.0f}s")
    res = dict(spec=spec, run=rid, config=cfg, params_trainable=npar, params_total=ntot, phases=tr, epochs_p1_p2=a.epochs, epochs_p3=(a.epochs if plain6 else a.epochs_p3), node=socket.gethostname(), slurm_job=os.environ.get("SLURM_JOB_ID"),
               max_steps_override=a.max_steps, amp_bf16=a.amp, gpu=torch.cuda.get_device_name(0), train_sec=round(t_tr, 1),
               score_sec=round(t_score, 1), splits=splits, cells=cells, selection_score=D.selection_score(splits), world=spec["world"])
    if spec["stage"] != "selection" and not a.no_ue:
        t2 = time.time()
        with torch.backends.cudnn.flags(enabled=False):
            u, uitems, li = UE.run_U(model, wd, dev, spec["seed"])
            res["U"] = u; log(f"U done {time.time() - t2:.0f}s layer {li}")
            e, eitems = UE.run_E(model, wd, li, dev, spec["seed"], steps=a.das_steps)
            res["E"] = e
        res["ue_sec"] = round(time.time() - t2, 1)
        D.write_items(os.path.join(odir, rid + "_ue_items.jsonl.gz"), [dict(kind="U", **i) for i in uitems] + [dict(kind="E", **i) for i in eitems])
    D.write_items(os.path.join(odir, rid + "_items.jsonl.gz"), rows)
    res["wall_sec"] = round(time.time() - t_all, 1)
    with open(fn + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    os.replace(fn + ".tmp", fn)
    log("done", rid, f"wall {res['wall_sec']}s (train {res['train_sec']}, score {res['score_sec']}, ue {res.get('ue_sec')})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="llama"); ap.add_argument("--emb", default="frozen"); ap.add_argument("--regime", default="plain")
    ap.add_argument("--cid", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--world", default="data_final_a1/seed0"); ap.add_argument("--stage", default="check")
    ap.add_argument("--manifest", default=""); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--epochs_p3", type=int, default=1); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max_steps", type=int, default=0, help="truncate each phase (pipeline check only)")
    ap.add_argument("--fisher_n", type=int, default=256); ap.add_argument("--buffer_cap", type=int, default=5000)
    ap.add_argument("--das_steps", type=int, default=200); ap.add_argument("--no_ue", action="store_true"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--amp", default="auto")
    a = ap.parse_args()
    dev = "cuda"
    a.amp = (torch.cuda.get_device_capability()[0] >= 8) if a.amp == "auto" else bool(int(a.amp))
    specs = [dict(stage=a.stage, arch=a.arch, emb=a.emb, regime=a.regime, cid=a.cid, seed=a.seed, world=a.world)]
    if a.manifest in ("selection", "scored"):      # planned in-process (no python on the login node)
        import e67_grid as G
        specs = (G.plan_selection() if a.manifest == "selection" else G.plan_scored())[a.shard::a.nshards]
    elif a.manifest:
        specs = json.load(open(a.manifest, encoding="utf-8"))[a.shard::a.nshards]
    for s in specs:
        try:
            run_one(s, a, dev, log=lambda *x: print(*x, flush=True))
        except Exception:
            traceback.print_exc()
            os.makedirs(os.path.join(OUT, s["stage"]), exist_ok=True)
            with open(os.path.join(OUT, s["stage"], run_id(s) + ".err.txt"), "w") as f:
                f.write(traceback.format_exc())


if __name__ == "__main__":
    main()
