"""E67 exploratory (reported separately): Qwen2.5-7B (base, cached, Apache-2.0; HF_HOME=/coc/flash10/ksingara3/home_cache/huggingface, offline) reads a
stream excerpt in context, then the forced-choice items are scored by candidate log-prob given excerpt + prefix.  No training, no weights changed.
Excerpt (fits ~28k Qwen tokens, one experience per line, tokens joined by spaces, ';' kept, stream order P1 -> P2 -> P3 kept):
  n_p12 random P1 and n_p12 random P2 experiences, then ALL P3 experiences of a random subset of `chunks_per_k` new chunks per k
  (the movement presentations and their false-chunk statements) plus their one-shot context, then the P3 padding is omitted.
Items scored: M2 / F2a / Fabs of the chosen chunks (same rules as e67_data), plus 150 F0 and 150 M0 items (controls).
Usage: python e67_qwen.py --world data_final_a1/seed0 --seed 0   (the scored worlds are touched only after the author's go)"""
import argparse, json, os, sys, time
import numpy as np
import torch
os.environ.setdefault("HF_HOME", "/coc/flash10/ksingara3/home_cache/huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import e67_data as D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "e67", "qwen")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--n_p12", type=int, default=150); ap.add_argument("--chunks_per_k", type=int, default=6); ap.add_argument("--n_ctrl", type=int, default=150)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    t0 = time.time()
    wd = D.world_dir(a.world)
    rng = np.random.default_rng(a.seed + 99)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    ph = {p: D.read_jsonl(os.path.join(wd, f"{p}.jsonl")) for p in ("P1", "P2", "P3")}
    ch = json.load(open(os.path.join(wd, "chunks.json"), encoding="utf-8"))
    chosen = []
    for k in sorted({c["k"] for c in ch["new"]}):
        cs = [c["id"] for c in ch["new"] if c["k"] == k]
        chosen += [cs[i] for i in rng.permutation(len(cs))[:a.chunks_per_k]]
    cset = set(chosen)
    p1 = [ph["P1"][i] for i in sorted(rng.permutation(len(ph["P1"]))[:a.n_p12])]
    p2 = [ph["P2"][i] for i in sorted(rng.permutation(len(ph["P2"]))[:a.n_p12])]
    p3 = [e for e in ph["P3"] if e["unit"] in cset or (isinstance(e["unit"], str) and e["unit"].startswith("h"))]
    exps = p1 + p2 + p3
    text = "".join(" ".join(e["tokens"]) + "\n" for e in exps)
    ids = tok(text, return_tensors="pt").input_ids.cuda()
    print("excerpt experiences", len(exps), "qwen tokens", ids.shape[1], flush=True)
    tests = D.load_tests(wd, ("M2", "F2a", "Fabs", "F0", "M0"))
    items = []
    for sp, its in tests.items():
        if sp in ("M2", "F2a", "Fabs"):
            items += [i for i in its if i["meta"].get("chunk") in cset]
        else:
            items += [its[i] for i in rng.permutation(len(its))[:a.n_ctrl]]
    with torch.no_grad():
        out = model(ids, use_cache=True)
        past, L = out.past_key_values, ids.shape[1]
        nl = tok("\n", add_special_tokens=False).input_ids
        scores = []
        for ii, it in enumerate(items):
            pre = tok(" ".join(it["prefix"]), add_special_tokens=False).input_ids if it["prefix"] else []
            sc = []
            for c in it["cands"]:
                full = tok(" ".join(it["prefix"] + c), add_special_tokens=False).input_ids
                assert full[:len(pre)] == pre, "tokenisation boundary"
                x = torch.tensor([full], device="cuda")
                lg = model(x, past_key_values=past, use_cache=True).logits[0].float()
                past.crop(L)
                # token full[0] is predicted from the excerpt's last position (the final "\n"), the rest from the previous token
                last = out.logits[0, -1].float()[None]
                lp = torch.log_softmax(torch.cat([last, lg[:-1]]), -1)
                tg = torch.tensor(full, device="cuda")
                lps = lp[torch.arange(len(full)), tg]
                sc.append(float(lps[len(pre):].sum()))
            scores.append(sc)
            if ii % 100 == 0:
                print(ii, len(items), f"{time.time() - t0:.0f}s", flush=True)
    rows = D.item_rows(items, scores)
    splits, cells = D.summarize(rows)
    os.makedirs(OUT, exist_ok=True)
    rid = f"qwen25_7b_incontext_s{a.seed}{a.tag}"
    res = dict(run=rid, model=a.model, world=a.world, excerpt_experiences=len(exps), excerpt_qwen_tokens=int(ids.shape[1]), chunks=chosen, n_items=len(items),
               splits=splits, cells=cells, wall_sec=round(time.time() - t0, 1), gpu=torch.cuda.get_device_name(0), exploratory=True)
    D.write_items(os.path.join(OUT, rid + "_items.jsonl.gz"), rows)
    json.dump(res, open(os.path.join(OUT, rid + ".json"), "w", encoding="utf-8"), indent=1)
    print("done", rid, res["wall_sec"], flush=True)


if __name__ == "__main__":
    main()
