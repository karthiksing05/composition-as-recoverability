import json,sys
for s in range(5):
    for w in ("","/val"):
        st=json.load(open(f"seed{s}{w}/stats.json"))
        fm=st["freq_match_old"]["token_ngram_ratio_median"]
        fk={k:v["token_ngram_ratio_median"] for k,v in st["freq_match_new_by_k"].items()}
        dn={k:v["unseen_before_P3"] for k,v in st["distinct_new_chunks_per_k"].items()}
        ph={k:(v["experiences"],v["max_len"]) for k,v in st["phases"].items()}
        L=st["leak"]
        m2={k:v["after"] for k,v in L["M2"]["by_k_variant"].items()}
        f2={k:v["after"] for k,v in L["F2a"]["by_k_variant"].items()}
        fa={k:v["after"] for k,v in L["Fabs"]["by_k_variant"].items()}
        print(f"seed{s}{w} old={fm} new={fk} distinct={dn} phases={ph}")
        print("  M2",m2,"F2a",f2,"Fabs",fa)
        print("  items_after",{k:v["items_after"] for k,v in L.items()})
        if w=="" :
            wk=st["weak_design_check"]
            print("  seen_tri",{k:v["seen_trigram"] for k,v in wk.items() if k.startswith(("M2","F2a"))})
            print("  W2",{k:v["W2"] for k,v in wk.items() if k.startswith(("M2","F2a"))}, "W0",{v["W0"] for k,v in wk.items()}, "W1",{k:v["W1"] for k,v in wk.items() if k.startswith("M2")})
