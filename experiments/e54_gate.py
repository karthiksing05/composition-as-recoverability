"""E54 stage-1 gate table from results/e54/stage1_*.json (P0: R0 = 1, perception >= 0.9, R1/R2 >= 0.9 on W, >= 0.8 on S1-S4, kappa >= 0.8 on S5).
usage: python e54_gate.py results/e54/stage1_V8_sc0.1_s0.json  -> prints a table and writes <json>.gate.txt"""
import json, sys, os

p = sys.argv[1]
r = json.load(open(p))
L = []
pr = r.get("perception", {})
for k, v in pr.items():
    L.append(f"perception {k}: z_linear_R2 {v['z_linear_r2']:.3f}  recon_R2 {v['recon_r2']:.3f}  hidden_frac {v['frac_hidden']:.2f}")
L.append("checks: " + json.dumps(r.get("checks", {})))
mean = lambda x: sum(x) / len(x)
# Amendment A1: the held-out-pairing S3 item; R2 below 0.8 -> the item leaves (status file read by e54_eval.s3_status)
ST = "in"
if "_a1" in p and "L/r2" in r:
    S = r["L/r2"]["S3"]; hv = min(min(S[k]["role_transfer"], S[k]["ans"]) for k in S if k.endswith("heldout"))
    ST = "in" if hv >= 0.8 else "left"
    json.dump(dict(S3_heldout_item=ST, r2_heldout_min_of_transfer_and_answers=hv, source=os.path.basename(p)), open(os.path.dirname(p) + "/a1_status.json", "w"), indent=1)
    L.append(f"A1 re-gate: R2 held-out-pairing S3 min(role transfer, answers) = {hv:.3f} -> item {'REMAINS in the benchmark' if ST == 'in' else 'LEAVES the benchmark (S3 = canonical-to-converse transfer on seen templates)'}")
L.append("\nitem values (gate: W >= .9, S1-S4 >= .8, S5 kappa >= .8; * = below gate for R1/R2)")
L.append(f"{'fmt/sys':8s} {'ID':>6s} {'W':>6s} {'S1':>6s} {'S2':>6s} {'S3':>6s} {'S3ans':>6s} {'S4':>6s} {'S4drop':>7s} {'S5k':>6s} {'S5kpos':>7s} {'S5shuf':>7s}")
for key in sorted(k for k in r if "/" in k):
    x = r[key]
    idv = mean([v["acc"] for k, v in x["W"].items() if k.startswith("ID/")]); w = mean([v["acc"] for k, v in x["W"].items() if k.startswith("W/")])
    s1 = mean([v["mean"] for v in x["S1"].values()])
    s2 = max(min(v["min_fig_to_C"], v["min_gnd_kept"]) for v in x["S2"]["summary"].values())
    s3 = s3a = float("nan")
    if "S3" in x:
        cells = [k for k in x["S3"] if not (k.endswith("heldout") and ST == "left")]
        s3 = min(x["S3"][k]["role_transfer"] for k in cells); s3a = min(x["S3"][k]["ans"] for k in cells)
    s4 = drop = float("nan")
    if "S4" in x:
        s4 = min(x["S4"]["plain"]["added_after"], x["S4"]["plain"]["W_after"]); drop = x["S4"]["plain"]["drop"]
    s5 = min(v["kappa_sem"] for v in x["S5"].values()); s5p = min(v["kappa_pos"] for v in x["S5"].values()); s5s = min(v["kappa_shuf"] for v in x["S5"].values())
    L.append(f"{key:8s} {idv:6.3f} {w:6.3f} {s1:6.3f} {s2:6.3f} {s3:6.3f} {s3a:6.3f} {s4:6.3f} {drop:7.3f} {s5:6.3f} {s5p:7.3f} {s5s:7.3f}")
L.append("\ndetail per group")
for key in sorted(k for k in r if "/" in k):
    x = r[key]
    L.append(f"[{key}] W/ID: " + ", ".join(f"{k}={v['acc']:.3f}" for k, v in x["W"].items()))
    L.append(f"[{key}] S1 (fig-role, gnd-role): " + ", ".join(f"{k}=({v['fig']:.3f},{v['gnd']:.3f})" for k, v in x["S1"].items()))
    L.append(f"[{key}] S2 per rank: " + ", ".join(f"r{k}: pass={v['pass_']} ctrl_ok={v['ctrl_ok']} figC>={v['min_fig_to_C']:.3f} gndK>={v['min_gnd_kept']:.3f}" for k, v in x["S2"]["summary"].items()))
    if "S3" in x:
        L.append(f"[{key}] S3: " + ", ".join(f"{k}: transfer={v['role_transfer']:.3f} ans={v['ans']:.3f}" for k, v in x["S3"].items()))
    L.append(f"[{key}] S5 kappa_sem/pos/shuf, mlp_gap, rand-weights: " + "; ".join(
        f"{k}: {v['kappa_sem']:.3f}/{v['kappa_pos']:.3f}/{v['kappa_shuf']:.3f}, {v.get('mlp_gap', float('nan')):.3f}, {v.get('random_weights_kappa_sem', float('nan')):.3f}" for k, v in x["S5"].items()))
    if "S4" in x:
        L.append(f"[{key}] S4: " + "; ".join(f"{m}: W {v['W_before']:.3f}->{v['W_after']:.3f} added {v['added_after']:.3f}" for m, v in x["S4"].items()))
open(p.replace(".json", ".gate.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
