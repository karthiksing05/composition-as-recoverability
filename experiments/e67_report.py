"""E67 report: seed-mean tables from the e68-schema exports (results/e67/*_seed*.json) and per-run JSONs; M2 k4_new, M2_ret, E controls, nodes."""
import json, glob, os, collections
import numpy as np
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "e67")
R = collections.defaultdict(dict)
for p in glob.glob(O + "/*_seed[0-4].json"):
    j = json.load(open(p)); R[j["system"]][j["seed"]] = j["items"]
def m(items, sp, f=lambda r: True):
    v = []
    for s, it in items.items():
        rows = [r for r in it.get(sp, []) if f(r)]
        if rows: v.append(np.mean([r[4] for r in rows]))
    return float(np.mean(v)) if v else float("nan")
cols = ["F0","F2a","M0","M1","M2","M2k4n","M2ret","M3","M3ctl","M4a","M4b","M4c","U","E_das"]
print("system | n | " + " | ".join(cols) + " | M2ub | E_rand E_none E_full")
meta = collections.defaultdict(dict)
for p in glob.glob(O + "/scored/*.json"):
    j = json.load(open(p))
    if "E" in j or j["spec"]["arch"] == "knn":
        s = j["spec"]; nm = "W5" if s["arch"] == "knn" else f"{s['arch']}-{s['emb']}-{s['regime']}"
        meta[nm][s["seed"]] = j
for sy in sorted(R):
    its = list(R[sy].values())
    row = []
    for c in cols:
        if c == "M2k4n": row.append(m_ := np.mean([np.mean([r[4] for r in it["M2"] if r[1]==4 and r[2]=="new"]) for it in its]))
        elif c == "M2ret":
            v = []
            for it in its:
                byc = collections.defaultdict(list)
                for r in it.get("M4c", []): byc[r[3]].append(r[4])
                keep = {k for k, x in byc.items() if all(x)}
                rr = [r[4] for r in it["M2"] if r[3] in keep]
                if rr: v.append(np.mean(rr))
            row.append(np.mean(v) if v else float("nan"))
        else: row.append(m(R[sy], c) if True else 0)
    mm = meta.get(sy, {})
    ub = np.mean([j["splits"]["M2"]["bin_unitbreak"] for j in mm.values()]) if mm else float("nan")
    ctl = ""
    if sy != "W5" and mm and "E" in next(iter(mm.values())):
        def g(kind, j):
            E = j["E"]; bl, bd = E["best_layer"], E["best_d_by_val"]
            d = {"rand": bd, "none": 0}.get(kind)
            return next((x["both"] for x in E["rows"] if x["kind"] == kind and x["layer"] == bl and (kind == "full" or x["d"] == d)), np.nan)
        ctl = " ".join(f"{np.mean([g(k, j) for j in mm.values()]):.3f}" for k in ("rand", "none", "full"))
    print(f"{sy} | {len(R[sy])} | " + " | ".join(f"{x:.3f}" for x in row) + f" | {ub:.3f} | {ctl}")
# nodes
nd = collections.Counter()
for sy, d in meta.items():
    for j in d.values(): nd[(j.get("node"), j.get("gpu"))] += 1
for p in glob.glob(O + "/selection/*.json"):
    j = json.load(open(p)); nd[("sel:" + str(j.get("node")), j.get("gpu"))] += 1
print("NODES", dict(nd))
sel = json.load(open(O + "/selected.json"))
print("SELECTED", {k: v["cid"] for k, v in sel.items()})
# qwen
for p in sorted(glob.glob(O + "/qwen/qwen25_7b_incontext_s[0-4].json")):
    j = json.load(open(p)); print("QWEN", os.path.basename(p), {k: round(v["acc"], 3) for k, v in j["splits"].items()}, j["gpu"], j["excerpt_qwen_tokens"])
