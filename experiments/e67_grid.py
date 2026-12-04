"""E67 grid planner (PLAN_R15, Scope at registration).
  python e67_grid.py plan_selection   -> results/e67/manifest_selection.json : 5 arch x 2 emb x 3 regime x 6 configs = 180 runs, trained once on the
                                         validation world of seed 0 (data_final_a1/seed0/val, training seed 1000)
  python e67_grid.py select           -> results/e67/selected.json : per (arch, emb, regime) the config with the highest mean of the F0, F2a, M0, M2
                                         split scores on that validation world; ties -> fewer trainable parameters, then lower config id
  python e67_grid.py plan_scored      -> results/e67/manifest_scored.json : the selected configs x seeds 0-4 = 150 runs (data_final_a1/seed{S})
Run a manifest with e67_run.py --manifest ... --shard i --nshards n (see e67_grid.sbatch)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "e67")
ARCHS = ("llama", "mamba", "lstm", "mlp", "slot")
EMBS = ("frozen", "trained")
REGIMES = ("plain", "ewc", "replay")
SEEDS = range(5)
SEL_WORLD, SEL_SEED = "data_final_a1/seed0/val", 1000


def rid(a, e, r, c, s):
    return f"{a}_{e}_{r}_c{c}_s{s}"


def plan_selection():
    # config-major order so that every shard mixes architectures / regimes (cost balance)
    return [dict(stage="selection", arch=a, emb=e, regime=r, cid=c, seed=SEL_SEED, world=SEL_WORLD)
            for c in range(6) for r in REGIMES for e in EMBS for a in ARCHS]


def select():
    sel = {}
    for a in ARCHS:
        for e in EMBS:
            for r in REGIMES:
                rows = []
                for c in range(6):
                    p = os.path.join(OUT, "selection", rid(a, e, r, c, SEL_SEED) + ".json")
                    if not os.path.exists(p):
                        raise SystemExit(f"missing selection run {p}")
                    j = json.load(open(p, encoding="utf-8"))
                    rows.append(dict(cid=c, score=j["selection_score"], params=j["params_trainable"], config=j["config"]))
                best = max(rows, key=lambda x: (round(x["score"], 12), -x["params"], -x["cid"]))
                sel[f"{a}|{e}|{r}"] = dict(cid=best["cid"], score=best["score"], params=best["params"], all=[(x["cid"], x["score"], x["params"]) for x in rows])
    json.dump(sel, open(os.path.join(OUT, "selected.json"), "w", encoding="utf-8"), indent=1)
    return sel


def plan_scored():
    sel = json.load(open(os.path.join(OUT, "selected.json"), encoding="utf-8"))
    out = [dict(stage="scored", arch=a, emb=e, regime=r, cid=sel[f"{a}|{e}|{r}"]["cid"], seed=s, world=f"data_final_a1/seed{s}")
           for s in SEEDS for r in REGIMES for e in EMBS for a in ARCHS]
    # Amendment 2 secondary arm: plain regime with the plain-selected config, P3 for 6 epochs ("plain6")
    out += [dict(stage="scored", arch=a, emb=e, regime="plain6", cid=sel[f"{a}|{e}|plain"]["cid"], seed=s, world=f"data_final_a1/seed{s}")
            for s in SEEDS for e in EMBS for a in ARCHS]
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    if cmd == "plan_selection":
        m = plan_selection(); json.dump(m, open(os.path.join(OUT, "manifest_selection.json"), "w"), indent=0); print(len(m), "runs")
    elif cmd == "select":
        s = select()
        for k, v in s.items():
            print(k, "cid", v["cid"], round(v["score"], 4), v["params"])
    elif cmd == "plan_scored":
        m = plan_scored(); json.dump(m, open(os.path.join(OUT, "manifest_scored.json"), "w"), indent=0); print(len(m), "runs")
