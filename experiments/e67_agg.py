"""E67 aggregator: per-system split tables (mean +- sd over seeds) from results/e67/{selection,scored}/*.json.
usage: python e67_agg.py [--stage scored|selection|check] -> results/e67/tables_<stage>.md (+ .json)
Columns: F0 F2a Fabs M0 M1 M2 (4-way) M2 vs-unitbreak (binary) M3 M3ctl M4a M4b U (whole score) E (DAS both phrasings at the d chosen on the
fit-validation units) E controls.  Per-cell (k, variant) tables for M2 / F2a / Fabs follow.  Per-item correctness for the cluster bootstrap
lives in <run>_items.jsonl.gz and <run>_ue_items.jsonl.gz (keys: chunk, k, variant, correct)."""
import argparse, json, os
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "e67")
SPL = ["F0", "F2a", "Fabs", "M0", "M1", "M2", "M2ub", "M3", "M3ctl", "M4a", "M4b", "M4c"]


def ms(v):
    v = [x for x in v if x is not None]
    return "-" if not v else (f"{np.mean(v):.3f}" if len(v) == 1 else f"{np.mean(v):.3f}+-{np.std(v):.3f}")


def vals(r):
    s = r["splits"]
    d = {k: s[k]["acc"] for k in s}
    if "M2" in s:
        d["M2ub"] = s["M2"].get("bin_unitbreak")
    if "U" in r:
        d["U"] = r["U"]["test_whole"]
    if "E" in r:
        E = r["E"]; bd, bl = E["best_d_by_val"], E["best_layer"]
        g = lambda kind, dd: next((x["both"] for x in E["rows"] if x["kind"] == kind and x["layer"] == bl and x["d"] == dd), None)
        d["E_das"], d["E_rand"], d["E_none"] = g("das", bd), g("rand", bd), g("none", 0)
        d["E_full"] = next((x["both"] for x in E["rows"] if x["kind"] == "full" and x["layer"] == bl), None)
    return d


def export(stage):
    """per-run records in the e68 schema -> results/e67/<system>_seed<S>.json : {system, seed, items: {split: [[id, k, variant, chunk, correct]]}}.
    system = arch-emb-regime (W5 for the kNN-LM).  U / E_das (DAS both-phrasings at the d chosen on the fit-validation units) are added as splits."""
    import gzip
    dd = os.path.join(OUT, stage)
    n = 0; xd = OUT if stage == "scored" else os.path.join(OUT, "export_" + stage); os.makedirs(xd, exist_ok=True)   # e68 reads results/e67/*_seed*.json
    for f in sorted(os.listdir(dd)):
        if not f.endswith(".json") or f.endswith(".err.json"):
            continue
        r = json.load(open(os.path.join(dd, f), encoding="utf-8"))
        sp = r["spec"]; rid = r["run"]
        name = "W5" if sp["arch"] == "knn" else f"{sp['arch']}-{sp['emb']}-{sp['regime']}"
        items = {}
        for l in gzip.open(os.path.join(dd, rid + "_items.jsonl.gz"), "rt", encoding="utf-8"):
            x = json.loads(l)
            items.setdefault(x["split"], []).append([x["id"], x["k"], x["variant"], x["chunk"], x["correct"]])
        p = os.path.join(dd, rid + "_ue_items.jsonl.gz")
        if os.path.exists(p):
            bd, bl = r["E"]["best_d_by_val"], r["E"]["best_layer"]
            for l in gzip.open(p, "rt", encoding="utf-8"):
                x = json.loads(l)
                if x["kind"] == "U":
                    items.setdefault("U", []).append([f"U_{x['whole']}", x["k"], None, x["chunk"], x["correct"]])
                else:
                    items.setdefault("E_das", []).append([x["id"], x["k"], None, x["chunk"], x[f"das|{bl}|{bd}"]])
        json.dump(dict(system=name, seed=sp["seed"], run=rid, items=items), open(os.path.join(xd, f"{name}_seed{sp['seed']}.json"), "w"))
        n += 1
    print("exported", n, "runs to", xd)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="scored"); ap.add_argument("--export", action="store_true"); a = ap.parse_args()
    if a.export:
        export(a.stage); return
    dd = os.path.join(OUT, a.stage)
    runs = [json.load(open(os.path.join(dd, f), encoding="utf-8")) for f in sorted(os.listdir(dd)) if f.endswith(".json") and not f.endswith(".err.json")]
    by = {}
    for r in runs:
        sp = r["spec"]; by.setdefault((sp["arch"], sp["emb"], sp["regime"]), []).append(r)
    cols = SPL + ["U", "E_das", "E_rand", "E_none", "E_full"]
    L = [f"# E67 {a.stage}: accuracy per system (mean+-sd over seeds; selection score on the validation world)", "",
         "| system | cfg | seeds | params | " + " | ".join(cols) + " | sel |", "|" + "---|" * (len(cols) + 5)]
    summ = {}
    for key in sorted(by):
        rs = by[key]; vs = [vals(r) for r in rs]
        row = {c: [v.get(c) for v in vs] for c in cols}
        summ["|".join(key)] = {c: (None if not [x for x in row[c] if x is not None] else float(np.mean([x for x in row[c] if x is not None]))) for c in cols}
        L.append(f"| {'/'.join(key)} | {sorted({r['config']['cid'] for r in rs})} | {len(rs)} | {rs[0]['params_trainable']} | "
                 + " | ".join(ms(row[c]) for c in cols) + f" | {ms([r.get('selection_score') for r in rs])} |")
    for sp in ("M2", "F2a", "Fabs"):
        L += ["", f"## {sp} by (k, variant)", ""]
        cells = sorted({c for r in runs for c in r["cells"] if c.startswith(sp + "|")})
        L += ["| system | " + " | ".join(c.split("|", 1)[1] for c in cells) + " |", "|" + "---|" * (len(cells) + 1)]
        for key in sorted(by):
            L.append(f"| {'/'.join(key)} | " + " | ".join(ms([r["cells"][c]["acc"] for r in by[key] if c in r["cells"]]) for c in cells) + " |")
    open(os.path.join(OUT, f"tables_{a.stage}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(summ, open(os.path.join(OUT, f"tables_{a.stage}.json"), "w", encoding="utf-8"), indent=1)
    print(f"{len(runs)} runs, {len(by)} systems -> tables_{a.stage}.md")


if __name__ == "__main__":
    main()
