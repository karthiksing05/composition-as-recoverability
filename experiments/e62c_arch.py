"""E62 part 3 (R13_CLASSES.md Part 3): the E43 falsifier on Mamba-2.8b (state-spaces/mamba-2.8b-hf), E60 adapter (fp32, slow scan path).
Everything of E43 run() is reused; only run_batch is replaced to hook the Mamba backbone (hook 0 = embedding output, l = output of
mixer block l-1; answers = logits at the last real token of the full prompt, right padding as in E60)."""
import argparse, json, os
import numpy as np
import torch
import e4_pretrained as E
import e43_falsifier as F
import e60_lm_arch as A


@torch.no_grad()
def run_batch_mamba(tok, mod, prompts, dev, cand, capture=None, patch=None, add=None, li_add=None):
    B = len(prompts)
    enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
    last = enc["attention_mask"].sum(1) - 1
    emb_mod, blocks = mod.m.backbone.embeddings, mod.m.backbone.layers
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
        hs = mod.m.base_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).last_hidden_state
    finally:
        for h in hooks:
            h.remove()
    ar = torch.arange(B, device=dev)
    lg = mod.get_output_embeddings()(hs[ar, last]).float()
    res = torch.gather(lg, 1, torch.tensor(cand, device=dev))
    if capture is not None:
        return res.cpu().numpy(), [torch.stack(c) for c in cap]
    return res.cpu().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="state-spaces/mamba-2.8b-hf"); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outdir", default="results/e62"); ap.add_argument("--small", action="store_true"); ap.add_argument("--align", action="store_true")
    a = ap.parse_args()
    A.FAM = A.family(a.model)
    assert A.FAM == "mamba"
    if a.align:
        import e62_falsifier_align as F
    E.ALPHAS = np.logspace(-3, 9, 25)
    F.load_lm = A.load60
    F.extract = A.extract60  # no-op cut for mamba
    F.run_batch = run_batch_mamba
    os.makedirs(a.outdir, exist_ok=True)
    fn = os.path.join(a.outdir, f"{a.model.replace('/', '_')}_s{a.seed}{'_small' if a.small else ''}.json")
    if os.path.exists(fn):
        raise SystemExit("done")
    r = F.run(a.model, a.seed, "cuda", fn, a.small)
    with open(fn + ".tmp", "w", encoding="utf-8") as f:
        json.dump(r, f)
    os.replace(fn + ".tmp", fn)
