"""E54 aggregation: frontier (stage1f / stage2) and reference (stage1 R0/R1/R2) result jsons -> one table, per system and V, mean over seeds.
usage: python e54_agg.py [--stage stage2] [--refs stage1] [--scale 1.0] [--out results/e54/agg_stage2.md]   (compute node only, numpy + json)
Columns (seed means): ID, W; S1 at k = 0 / 1 / 4 (mean over figure and ground role, groups), S1 ground role; S2 best-rank min(fig->C, gnd kept) and pass;
S2 positional patch (L: canonical figure -> donor, converse ground -> donor); S3 seen-template role transfer, held-out-pairing transfer and answers (counted
only while the A1 status is not 'left'); S4 plain drop / added; S5 kappa by meaning / by position / shuffled floor.
Item verdicts use the pass criteria of the gate (S1-S4 >= 0.8, S5 kappa >= 0.8; S4 also drop <= 0.05) on seed means, per PLAN_R11 'Headline rule'.
S5 counts only together with S2 or S3 failing."""
import argparse, glob, json, os
import numpy as np

ROOT = "/coc/flash10/ksingara3/compositionality-theory/experiments/results/e54"
nan = float("nan")
mean = lambda x: float(np.mean(x)) if len(x) else nan


def metrics(r, status):
    m = {}
    m["ID"] = mean([v["acc"] for k, v in r["W"].items() if k.startswith("ID/")]); m["W"] = mean([v["acc"] for k, v in r["W"].items() if k.startswith("W/")])
    m["S1k0"] = mean([v["mean"] for v in r["S1"].values()]); m["S1k0_gnd"] = mean([v["gnd"] for v in r["S1"].values()])
    for k in (1, 4):
        a = r.get("S1_adapt", {}).get(f"k{k}")
        m[f"S1k{k}"] = mean([v["mean"] for v in a["groups"].values()]) if a else nan
        m[f"S1k{k}_gnd"] = mean([v["gnd"] for v in a["groups"].values()]) if a else nan
    sm = r["S2"]["summary"]
    m["S2"] = max(min(v["min_fig_to_C"], v["min_gnd_kept"]) for v in sm.values())
    m["S2pass"] = float(any(v["pass_"] and v["ctrl_ok"] for v in sm.values()))
    ss = r["S2"].get("summary_seen")
    m["S2seen"] = max(min(v["min_fig_to_C"], v["min_gnd_kept"]) for v in ss.values()) if ss else nan      # secondary: same operator on seen P_train parts
    p = r.get("S2_patch")
    m["S2patch_canon_fig"] = p["canon"]["fig_to_donor"] if p else nan; m["S2patch_conv_gnd"] = p["conv"]["gnd_to_donor"] if p else nan
    s3 = r.get("S3")
    if s3:
        seen = [k for k in s3 if not k.endswith("heldout")]; held = [k for k in s3 if k.endswith("heldout")]
        m["S3"] = min(s3[k]["role_transfer"] for k in seen); m["S3ans"] = min(s3[k]["ans"] for k in seen)
        m["S3held"] = min(s3[k]["role_transfer"] for k in held); m["S3held_ans"] = min(s3[k]["ans"] for k in held)
    else:
        m["S3"] = m["S3ans"] = m["S3held"] = m["S3held_ans"] = nan
    if "S4" in r:
        m["S4drop"] = r["S4"]["plain"]["drop"]; m["S4add"] = r["S4"]["plain"]["added_after"]; m["S4drop_replay"] = r["S4"]["replay"]["drop"]
    else:
        m["S4drop"] = m["S4add"] = m["S4drop_replay"] = nan
    m["S5k"] = min(v["kappa_sem"] for v in r["S5"].values()); m["S5kpos"] = min(v["kappa_pos"] for v in r["S5"].values())
    m["S5shuf"] = min(v["kappa_shuf"] for v in r["S5"].values())
    return m


def verdicts(m, status):
    f = {}
    f["S1"] = (m["S1k0_gnd"] <= 0.60) and (np.isnan(m["S1k4_gnd"]) or m["S1k4_gnd"] <= 0.70)     # P2: fails to read the new part
    f["S2"] = m["S2pass"] < 0.5
    s3 = m["S3"] < 0.8 or (status != "left" and not np.isnan(m["S3held"]) and min(m["S3held"], m["S3held_ans"]) < 0.8)
    f["S3"] = bool(s3) if not np.isnan(m["S3"]) else None
    f["S4"] = bool(m["S4add"] < 0.8 or m["S4drop"] > 0.05)
    f["S5"] = bool(m["S5k"] < 0.8)
    return f


def load(pattern):
    out = []
    for p in sorted(glob.glob(pattern)):
        out.append((p, json.load(open(p))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="stage2"); ap.add_argument("--refs", default="stage1"); ap.add_argument("--scale", default="1.0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    st_file = f"{ROOT}/a1_status.json"; status = json.load(open(st_file)).get("S3_heldout_item", "pending") if os.path.exists(st_file) else "pending"
    rows = {}   # (V, fmt, system) -> list of metric dicts over seeds
    srcs = {}
    for p, j in load(f"{ROOT}/{a.stage}_*_V*_sc{a.scale}_s*.json"):
        meta = j.get("meta")
        for k, r in j.items():
            if "/" in k and not k.startswith("cfg/"):
                rows.setdefault((meta["V"], k.split("/")[0], k.split("/")[1]), []).append(metrics(r, status)); srcs.setdefault((meta["V"], k.split("/")[0], k.split("/")[1]), []).append(os.path.basename(p))
    for p, j in load(f"{ROOT}/{a.refs}_V*_sc{a.scale}_s*_a1.json") + [x for x in load(f"{ROOT}/{a.refs}_V*_sc{a.scale}_s*.json") if not x[0].endswith("_a1.json")]:
        V = int(os.path.basename(p).split("_V")[1].split("_")[0])
        for k, r in j.items():
            if "/" in k and k.split("/")[1] in ("r0", "r1", "r2"):
                key = (V, k.split("/")[0], k.split("/")[1])
                if key in rows and srcs[key][0].startswith(a.refs) and not os.path.basename(p).endswith("_a1.json"):
                    continue            # prefer the A1 reference run (only L differs; S/T are unchanged by A1)
                rows.setdefault(key, []).append(metrics(r, status)); srcs.setdefault(key, []).append(os.path.basename(p))
    cols = ["ID", "W", "S1k0", "S1k0_gnd", "S1k1", "S1k4", "S1k4_gnd", "S2", "S2pass", "S2seen", "S2patch_canon_fig", "S2patch_conv_gnd", "S3", "S3ans", "S3held", "S3held_ans",
            "S4drop", "S4add", "S4drop_replay", "S5k", "S5kpos", "S5shuf"]
    L = [f"E54 aggregate (stage {a.stage}, scale {a.scale}; A1 status of the S3 held-out-pairing item: {status}); seed means, n = seeds", ""]
    L.append("| V | fmt | system | n | " + " | ".join(cols) + " | failed items (S1,S2,S3,S4,S5) |")
    L.append("|" + "---|" * (len(cols) + 5))
    summary = {}
    for key in sorted(rows):
        ms = rows[key]; mm = {c: float(np.nanmean([x[c] for x in ms])) if not all(np.isnan(x[c]) for x in ms) else nan for c in cols}
        v = verdicts(mm, status)
        fails = [k for k in ("S1", "S2", "S3", "S4", "S5") if v[k]]
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {len(ms)} | " + " | ".join(f"{mm[c]:.3f}" for c in cols) + " | " + (",".join(fails) or "none") + " |")
        summary[key] = (mm, v)
    L.append("")
    L.append("Headline rule (per frontier system and V, all formats it runs): P0 (references pass) and P1 (W, ID >= 0.90) plus failure on >= 3 of S1-S5 at V = 8 and >= 2 at V = 32; S5 counts only with S2 or S3 failing.")
    for V in sorted({k[0] for k in summary}):
        for fmt in ("L", "S", "T"):
            for sysn in sorted({k[2] for k in summary if k[0] == V and k[1] == fmt and k[2] not in ("r0", "r1", "r2")}):
                mm, v = summary[(V, fmt, sysn)]
                n = sum(bool(v[k]) for k in ("S1", "S2", "S3", "S4") if v[k] is not None) + (1 if v["S5"] and (v["S2"] or v["S3"]) else 0)
                need = 3 if V == 8 else 2
                L.append(f"V={V} {fmt}/{sysn}: P1 {'ok' if mm['W'] >= 0.9 and mm['ID'] >= 0.9 else 'NOT MET'}; failures counted {n} (need {need}) -> {'fails strong form' if n >= need else 'does not meet headline'}")
    txt = "\n".join(L) + "\n"
    out = a.out or f"{ROOT}/agg_{a.stage}_sc{a.scale}.md"
    open(out, "w").write(txt); print(txt)


if __name__ == "__main__":
    main()
