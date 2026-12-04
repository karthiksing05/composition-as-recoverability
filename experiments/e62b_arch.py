"""E62 part 2 (Phase B, notes/audit/R13_CLASSES.md Part 2): the E43 falsifier (operators none, slot1, probe, oracle) on
Flan-T5-XL and LLaDA-8B-Base.  Everything of the E43 run() is reused unchanged (nouns, splits, relations, ridge, layer rule,
edit construction, 3 noun seeds).  Adapters reuse e60_lm_arch.py (load60, cut, extract60, embed_bare60, forward_q conventions):
  - sentence/period states for the probe come from the prompt CUT at the sentence-final period (E60 convention);
  - answers: t5 = decoder first-step logits (encoder input = full prompt); llada = one-step unmasking, [MASK] appended to the prompt;
  - patches / additive vector act on the encoder block outputs (t5) / transformer block outputs (llada) of the FULL prompt
    (sentence + question), hook index 0 = embedding output (t5: encoder.dropout; llada: emb_drop), l = output of block l-1.
"""
import argparse, json, os
import numpy as np
import torch
import e4_pretrained as E
import e43_falsifier as F
import e60_lm_arch as A


@torch.no_grad()
def run_batch62(tok, mod, prompts, dev, cand, capture=None, patch=None, add=None, li_add=None):
    fam = A.FAM
    B = len(prompts)
    ar = torch.arange(B, device=dev)
    if fam == "t5":
        enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
        last = enc["attention_mask"].sum(1) - 1
        emb_mod, blocks = mod.m.encoder.dropout, mod.m.encoder.block
    else:
        ids = []
        for p in prompts:
            t = tok(p)["input_ids"]
            if t and t[-1] == tok.eos_token_id:
                t = t[:-1]
            ids.append(t + [A.LLADA_MASK])
        Lm = max(map(len, ids))
        x = torch.full((B, Lm), tok.pad_token_id, dtype=torch.long); am = torch.zeros(B, Lm, dtype=torch.long)
        for i, t in enumerate(ids):
            x[i, :len(t)] = torch.tensor(t); am[i, :len(t)] = 1
        x, am = x.to(dev), am.to(dev)
        last = am.sum(1) - 1
        emb_mod, blocks = mod.m.model.transformer.emb_drop, mod.m.model.transformer.blocks
    cap = [[None] * (len(blocks) + 1) for _ in range(B)] if capture is not None else None
    hooks = []

    def mk(l):
        def hook(_m, _i, o):
            t = o[0] if isinstance(o, tuple) else o
            if capture is not None:
                for b in range(B):
                    cap[b][l] = t[b, capture[b]].detach().clone()
            if patch is not None:
                t = t.clone()
                for b in range(B):
                    if patch[b] is not None:
                        t[b, patch[b][0]] = patch[b][1][l].to(t.dtype)
            if add is not None and l == li_add:
                t = t.clone() if patch is None else t
                for b in range(B):
                    if add[b] is not None:
                        t[b, add[b][0]] = t[b, add[b][0]] + add[b][1].to(t.dtype)
            if patch is None and not (add is not None and l == li_add):
                return None
            return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t
        return hook
    hooks.append(emb_mod.register_forward_hook(mk(0)))
    for l, blk in enumerate(blocks):
        hooks.append(blk.register_forward_hook(mk(l + 1)))
    try:
        if fam == "t5":
            dec = torch.full((B, 1), mod.config.decoder_start_token_id, device=dev)
            lg = mod.m(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], decoder_input_ids=dec).logits[:, 0].float()
        else:
            lg = mod.m(input_ids=x, attention_mask=am, use_cache=False).logits[ar, last].float()
    finally:
        for h in hooks:
            h.remove()
    res = torch.gather(lg, 1, torch.tensor(cand, device=dev))
    if capture is not None:
        return res.cpu().numpy(), [torch.stack(c) for c in cap]
    return res.cpu().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outdir", default="results/e62"); ap.add_argument("--small", action="store_true"); ap.add_argument("--align", action="store_true")
    a = ap.parse_args()
    A.FAM = A.family(a.model)
    if a.align:
        import e62_falsifier_align as F  # E43 run() with the alignment assertion turned into a per-triple filter
    E.ALPHAS = np.logspace(-3, 9, 25)
    F.load_lm = A.load60
    F.extract = A.extract60
    F.run_batch = run_batch62
    # same bare-noun code convention as E60 (no special tokens for the bidirectional models)
    _eb = F.embed_bare

    def embed_bare60(tok, mod, texts, layers, dev, bs=64):
        out = {}
        with torch.no_grad():
            for s in range(0, len(texts), bs):
                b = tok(texts[s:s + bs], padding=True, return_tensors="pt", add_special_tokens=False).to(dev)
                hs = mod(**b).hidden_states
                mask = b["attention_mask"].unsqueeze(-1).float()
                last = b["attention_mask"].sum(1) - 1
                ar = torch.arange(len(last))
                for li in layers:
                    h = hs[li]
                    out.setdefault(("mean", li), []).append(((h * mask).sum(1) / mask.sum(1)).float().cpu())
                    out.setdefault(("last", li), []).append(h[ar, last].float().cpu())
        return {k: torch.cat(v).numpy() for k, v in out.items()}
    F.embed_bare = embed_bare60
    os.makedirs(a.outdir, exist_ok=True)
    fn = os.path.join(a.outdir, f"{a.model.replace('/', '_')}_s{a.seed}{'_small' if a.small else ''}.json")
    if os.path.exists(fn):
        raise SystemExit("done")
    r = F.run(a.model, a.seed, "cuda", fn, a.small)
    with open(fn + ".tmp", "w", encoding="utf-8") as f:
        json.dump(r, f)
    os.replace(fn + ".tmp", fn)
