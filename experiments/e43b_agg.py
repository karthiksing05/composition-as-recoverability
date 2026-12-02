"""Aggregate E43b (notes/audit/PLAN_R9.md section E43b).  usage: python e43b_agg.py [results/e43b] [results/e43]
Writes summary.json and summary.txt into the E43b results directory.

(a) per (model, layer tag, alpha): pooled over relations (weights n), mean over seeds.  Registered refutation rule, evaluated for every
    cell: figure->C >= 0.8 AND ground unchanged (= B) >= 0.8 in BOTH phrasings, AND the random control at the same norm gives
    figure->C <= 0.1 (mean over the 3 draws, in both phrasings; the max draw is reported too), AND the whole probe's linear kappa < 0.3
    (E43 probe rows at that layer and the seed's selected code, converse figure target, mean over seeds; both kappa_sem and kappa_pos).
(b) whole and period probes (fitted on both phrasings), role accuracy and kappa on converse sentences, with unedited answer accuracy.
"""
import glob, json, os, sys
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results/e43b"
d43 = sys.argv[2] if len(sys.argv) > 2 else "results/e43"
short = lambda m: m.split("/")[-1]
lines, out = [], dict(a={}, b={})
P = lambda s="": lines.append(s)


def probe_stats(r, fs, layer, code):
    rows = [x for x in r["probe_rows"] if x["layer"] == layer and x["code"] == code]
    res = {}
    for tg in ("fig", "gnd"):
        res[tg] = {}
        for ph in ("can", "conv"):
            get = lambda s_: np.mean([x[f"rec_{ph}"] for x in rows if x["system"] == s_ and x["target"] == tg])
            m = get(fs); rs, rsem, rpos = get("ref_sum"), get("ref_sem"), get("ref_pos")
            res[tg][ph] = dict(role=float(np.mean([x[f"role_{ph}"] for x in rows if x["system"] == fs and x["target"] == tg])),
                               kappa_sem=(m - rs) / (rsem - rs), kappa_pos=(m - rs) / (rpos - rs))
    return res


def pool(rows):
    n = sum(x["n"] for x in rows)
    return {k: sum(x[k] * x["n"] for x in rows) / n for k in ("fig_A", "fig_B", "fig_C", "gnd_A", "gnd_B", "gnd_C", "both_correct")} | dict(n=n)


# ------------------------------------------------------------------ (a)
P("=== E43b (a): probe-edit scale sweep.  edit fig->C / gnd unchanged, per phrasing (can / conv); random control fig->C (mean of 3 draws, max draw)")
any_refuted = False
for model in ("microsoft/phi-4", "Qwen/Qwen3-8B", "allenai/OLMo-2-1124-7B"):
    fs = sorted(glob.glob(os.path.join(d, f"a_{model.replace('/', '_')}_s?.json")))
    if not fs:
        continue
    runs = [json.load(open(f, encoding="utf-8")) for f in fs]
    e43 = {r["seed"]: json.load(open(os.path.join(d43, f"{model.replace('/', '_')}_s{r['seed']}.json"), encoding="utf-8")) for r in runs}
    m = short(model)
    P(f"--- {m}  seeds {[r['seed'] for r in runs]}  layers/seed {[r['layers'] for r in runs]}  (nlayers {runs[0]['nlayers']})")
    for tag in ("sel", "two_thirds"):
        kap = {kn: float(np.mean([probe_stats(e43[r['seed']], 'whole', r['layers'][tag], r['code'] if 'code' in r else e43[r['seed']]['sel_whole'][1])['fig']['conv'][kn] for r in runs])) for kn in ("kappa_sem", "kappa_pos")}
        ru = float(np.mean([probe_stats(e43[r['seed']], 'whole', r['layers'][tag], e43[r['seed']]['sel_whole'][1])['fig']['conv']['role'] for r in runs]))
        P(f"  layer {tag} {[r['layers'][tag] for r in runs]}: E43 whole-probe converse fig kappa_sem {kap['kappa_sem']:.3f} kappa_pos {kap['kappa_pos']:.3f} role acc {ru:.3f}")
        for al in (0, 1, 10, 30, 100):
            cell = {}
            for ph in ("canonical", "converse"):
                per = {"edit": [], "rand": [], "randmax": []}
                for r in runs:
                    if al == 0:
                        rr = [x for x in r["rows"] if x["kind"] == "none" and x["phrasing"] == ph]
                        per["edit"].append(pool(rr)); continue
                    rr = [x for x in r["rows"] if x["kind"] == "edit" and x["layer_tag"] == tag and x["alpha"] == al and x["phrasing"] == ph]
                    per["edit"].append(pool(rr))
                    draws = [pool([x for x in r["rows"] if x["kind"] == "rand" and x["layer_tag"] == tag and x["alpha"] == al and x["phrasing"] == ph and x["draw"] == dd]) for dd in range(3)]
                    per["rand"].append(float(np.mean([x["fig_C"] for x in draws]))); per["randmax"].append(max(x["fig_C"] for x in draws))
                cell[ph] = dict(fig_C=float(np.mean([x["fig_C"] for x in per["edit"]])), gnd_B=float(np.mean([x["gnd_B"] for x in per["edit"]])),
                                fig_A=float(np.mean([x["fig_A"] for x in per["edit"]])), gnd_C=float(np.mean([x["gnd_C"] for x in per["edit"]])),
                                rand_fig_C=float(np.mean(per["rand"])) if per["rand"] else None, rand_fig_C_maxdraw=float(np.mean(per["randmax"])) if per["randmax"] else None,
                                n_per_seed=float(np.mean([x["n"] for x in per["edit"]])))
            if al == 0:
                P(f"    unedited: fig acc can/conv {cell['canonical']['fig_A']:.3f}/{cell['converse']['fig_A']:.3f}  gnd acc {cell['canonical']['gnd_B']:.3f}/{cell['converse']['gnd_B']:.3f}")
                out["a"].setdefault(m, {}).setdefault("unedited", cell)
                continue
            edit_ok = all(cell[ph]["fig_C"] >= 0.8 and cell[ph]["gnd_B"] >= 0.8 for ph in cell)
            rand_ok = all(cell[ph]["rand_fig_C"] <= 0.1 for ph in cell)
            ref = {kn: bool(edit_ok and rand_ok and kap[kn] < 0.3) for kn in kap}
            any_refuted |= any(ref.values())
            out["a"].setdefault(m, {}).setdefault(tag, {})[str(al)] = dict(cell=cell, edit_ok=bool(edit_ok), random_ok=bool(rand_ok), kappa=kap, refuted=ref)
            c, v = cell["canonical"], cell["converse"]
            P(f"    alpha {al:3d}: edit fig->C {c['fig_C']:.3f}/{v['fig_C']:.3f}  gnd unchanged {c['gnd_B']:.3f}/{v['gnd_B']:.3f}  (fig=A {c['fig_A']:.3f}/{v['fig_A']:.3f}, gnd->C {c['gnd_C']:.3f}/{v['gnd_C']:.3f})"
              f"  | random fig->C {c['rand_fig_C']:.3f}/{v['rand_fig_C']:.3f} (max draw {c['rand_fig_C_maxdraw']:.3f}/{v['rand_fig_C_maxdraw']:.3f})  | edit>=.8/.8 both {edit_ok}  random<=.1 {rand_ok}  refuted(kappa_sem,kappa_pos) {ref['kappa_sem']},{ref['kappa_pos']}")
    P()
out["a_any_refuted"] = bool(any_refuted)
P(f"REGISTERED REFUTATION RULE, any (model, layer, alpha) cell refuted: {any_refuted}")
P()
# ------------------------------------------------------------------ (b)
P("=== E43b (b): role assignment vs behavior (converse sentences of new nouns; probes fitted on both phrasings; seed mean)")
P("model | probe | role acc fig / gnd (conv) | kappa_sem fig / gnd (conv) | kappa_pos fig (conv) | answers: fig acc / gnd acc / both (canonical ; converse)")
for model in ("gpt2-large", "EleutherAI/pythia-1.4b"):
    fs = sorted(glob.glob(os.path.join(d, f"b_{model.replace('/', '_')}_s?.json")))
    if not fs:
        continue
    runs = [json.load(open(f, encoding="utf-8")) for f in fs]
    m = short(model)
    ans = {}
    for ph in ("canonical", "converse"):
        v = [pool([x for x in r["rows"] if x["kind"] == "none" and x["phrasing"] == ph]) for r in runs]
        ans[ph] = {k: float(np.mean([x[k] for x in v])) for k in ("fig_A", "gnd_B", "both_correct", "n")}
    out["b"][m] = dict(seeds=[r["seed"] for r in runs], answers=ans, selected={})
    for fsn, key in (("whole", "sel_whole"), ("period", "sel_period")):
        per = [probe_stats(r, fsn, r[key][0], r[key][1]) for r in runs]
        g = lambda tg, k: float(np.mean([p[tg]["conv"][k] for p in per]))
        o = dict(selected=[r[key] for r in runs], role_fig=g("fig", "role"), role_gnd=g("gnd", "role"), kappa_sem_fig=g("fig", "kappa_sem"), kappa_sem_gnd=g("gnd", "kappa_sem"), kappa_pos_fig=g("fig", "kappa_pos"))
        out["b"][m][fsn] = o
        P(f"{m} | {fsn} {o['selected']} | {o['role_fig']:.3f} / {o['role_gnd']:.3f} | {o['kappa_sem_fig']:.3f} / {o['kappa_sem_gnd']:.3f} | {o['kappa_pos_fig']:.2f} | "
          f"{ans['canonical']['fig_A']:.3f} / {ans['canonical']['gnd_B']:.3f} / {ans['canonical']['both_correct']:.3f} ; {ans['converse']['fig_A']:.3f} / {ans['converse']['gnd_B']:.3f} / {ans['converse']['both_correct']:.3f}  (n/seed {ans['converse']['n']:.0f})")
    w = out["b"][m]["whole"]; role = (w["role_fig"] + w["role_gnd"]) / 2
    near = max(ans["converse"]["fig_A"], ans["converse"]["gnd_B"]) <= 0.65
    mean_acc = {ph: (ans[ph]["fig_A"] + ans[ph]["gnd_B"]) / 2 for ph in ans}
    out["b"][m]["prediction"] = dict(whole_role_acc_conv=role, role_ge_0p8=bool(role >= 0.8), role_lt_0p65=bool(role < 0.65), answers_near_chance=bool(near),
                                     mean_fig_gnd_answer_acc=mean_acc, both_correct={ph: ans[ph]["both_correct"] for ph in ans})
    P(f"  prediction check {m}: whole-probe converse role acc (mean fig,gnd) {role:.3f} >= 0.8: {role >= 0.8};  < 0.65 (E11 reading does not replicate): {role < 0.65};  converse answer acc fig/gnd both <= 0.65 (my reading of 'near 0.5'): {near};"
      f" mean of fig and gnd answer acc can/conv {mean_acc['canonical']:.3f}/{mean_acc['converse']:.3f}; both-correct {ans['canonical']['both_correct']:.3f}/{ans['converse']['both_correct']:.3f} (the 'near 0.5' criterion is not registered numerically)")
# E43 random control (pythia step0), from the E43 summary
try:
    s43 = json.load(open(os.path.join(d43, "summary.json"), encoding="utf-8"))["pythia-1.4b@step0"]["probe"]
    for fsn in ("whole", "period"):
        a_ = s43[fsn]
        P(f"pythia-1.4b@step0 (E43 random control) | {fsn} | {a_['fig']['conv']['role']:.3f} / {a_['gnd']['conv']['role']:.3f} | {a_['fig']['conv']['kappa_sem']:.3f} / {a_['gnd']['conv']['kappa_sem']:.3f} | {a_['fig']['conv']['kappa_pos']:.2f} | answers not run (no behavior to score)")
        out["b"].setdefault("pythia-1.4b@step0", {})[fsn] = dict(role_fig=a_["fig"]["conv"]["role"], role_gnd=a_["gnd"]["conv"]["role"])
except Exception as e:
    P(f"(E43 control not read: {e})")
json.dump(out, open(os.path.join(d, "summary.json"), "w", encoding="utf-8"), indent=1)
open(os.path.join(d, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
