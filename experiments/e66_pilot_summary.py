import json,sys
R="/coc/flash10/ksingara3/compositionality-theory/experiments/results/e66/"
for tag,p in [("default","data/seed%d"),("zipf0.6","pilot_sweep/zipf0.6/seed%d"),("zipf1.3","pilot_sweep/zipf1.3/seed%d"),("small","pilot_sweep/small/seed%d"),("e2p2_0.2/pf1","pilot_sweep/e2p2_0.2/seed%d"),("pfalse.6/p3s.7","pilot_sweep/pfalse0.6/seed%d")]:
    for s in (0,1):
        d=json.load(open(R+p%s+"/stats.json"))
        ph=d["phases"]
        print(tag,s,"exps",[ph[x]["experiences"] for x in ph],"tok",[ph[x]["tokens"] for x in ph],
          "newchunks",[d["distinct_new_chunks_per_k"][k]["unseen_before_P3"] for k in d["distinct_new_chunks_per_k"]],
          "old ratio tok/stmt",d["freq_match_old"]["token_ngram_ratio_median"],d["freq_match_old"]["stmt_half_ratio_median"],
          "new",d["freq_match_new_by_k"]["4"]["token_ngram_ratio_median"],d["freq_match_new_by_k"]["4"]["stmt_half_ratio_median"],
          "leak",{k:d["leak"][k]["leak_rate"] for k in ("F2a","F2b","Fabs","M2","M3")},
          "left",{k:d["leak"][k]["items_after"] for k in ("F2a","F2b","Fabs","M2","M3","M3ctl")},
          "M2share",d["M2_surface_in_P3"])
