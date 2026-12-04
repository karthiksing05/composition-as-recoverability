"""E60 (Phase A2 of notes/audit/PLAN_R13.md): new language-model architectures through the E43/E56 pipeline.

Models (adapters here; E43 protocol, nouns, relations, splits, ridge, validation layer rule unchanged):
  mamba   state-spaces/mamba-2.8b-hf   recurrent SSM, causal; fp32 weights (the recurrence is numerically fragile in bf16)
  t5      google/flan-t5-xl            encoder-decoder.  States = ENCODER states of the prompt; answers = decoder first-step logits.
                                       The encoder is bidirectional, so sentence states (whole, period, CA) are extracted from the prompt
                                       CUT AT THE SENTENCE-FINAL PERIOD (no question in the input); the question state is read from the
                                       full prompt: 'q' = encoder state at the last token, 'qdec' = decoder state at step 0.
  llada   GSAI-ML/LLaDA-8B-Base       masked-diffusion LM, bidirectional.  Same cut for sentence states.  Answer = one-step unmasking of a
                                       [MASK] appended after "Answer: the" (argmax of the first-token logits among {A, B, C}); question
                                       state = hidden state at the [MASK] position.
Measures: E56 task success (can/conv f/g), E43 probe rows (ridge kappa), E56 CA, plus role transfer of a CANONICAL-fitted figure probe
(ridge on canonical sentences of fitting nouns, penalty and layer/code by canonical validation nouns) at the whole state, the period state
and the question state (E33/E11 'xfer_role_conv').  No patching, no edit and no activation write is run.
"""
import argparse, json, os, sys, types
import numpy as np
import torch
import e4_pretrained as E
import e43_falsifier as F
import e56_ca_lm as C
from e9_behavior import QUESTIONS, fmt
from e33_lm_controls import layer_list

FAM = "causal"
LLADA_MASK = 126336


def family(name):
    n = name.lower()
    return "mamba" if "mamba" in n else "t5" if "t5" in n else "llada" if "llada" in n else "causal"


class Wrap:
    """Presents every family as a causal-LM-like object for the E43/E56 hooks (base_model(...).hidden_states / last_hidden_state)."""

    def __init__(self, mod, fam):
        self.m, self.fam = mod, fam

    def __getattr__(self, k):
        return getattr(self.m, k)

    def _hs(self, kw):
        kw = dict(kw); kw.pop("use_cache", None); kw.pop("output_hidden_states", None)
        if self.fam == "t5":
            return self.m.encoder(input_ids=kw["input_ids"], attention_mask=kw["attention_mask"], output_hidden_states=True).hidden_states
        if self.fam == "llada":
            return self.m(input_ids=kw["input_ids"], attention_mask=kw["attention_mask"], use_cache=False, output_hidden_states=True).hidden_states
        return self.m.base_model(**kw, use_cache=False, output_hidden_states=True).hidden_states

    def base_model(self, **kw):
        hs = self._hs(kw)
        return types.SimpleNamespace(hidden_states=hs, last_hidden_state=hs[-1])

    def __call__(self, **kw):  # embed_bare: mod(**b, output_hidden_states=True).hidden_states
        return types.SimpleNamespace(hidden_states=self._hs(kw))


def load60(name, dev):
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoModel
    fam = family(name)
    if fam == "t5":
        tok = AutoTokenizer.from_pretrained(name)
        mod = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.bfloat16).to(dev).eval()
        mod.config.num_hidden_layers = mod.config.num_layers
    elif fam == "llada":
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        mod = AutoModel.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(dev).eval()
        if not hasattr(mod.config, "num_hidden_layers") or mod.config.num_hidden_layers is None:
            mod.config.num_hidden_layers = mod.config.n_layers
    elif name == "sana/gemma-2-2b-it":  # E64 Amendment 1: SANA's bundled text encoder (Gemma2Model, no LM head), SANA tokenizer
        snap = "/coc/flash10/ksingara3/home_cache/huggingface/hub/models--Efficient-Large-Model--Sana_1600M_1024px_diffusers/snapshots/ac0da2ff55fbe434795be0dce883042e4d49e2fc"
        tok = AutoTokenizer.from_pretrained(snap + "/tokenizer")
        mod, info = AutoModelForCausalLM.from_pretrained(snap + "/text_encoder", torch_dtype=torch.bfloat16, attn_implementation="eager",
                                                         tie_word_embeddings=True, output_loading_info=True)
        mod = mod.to(dev).eval()
        miss = [k for k in info["missing_keys"] if k != "lm_head.weight"]
        tied = bool(mod.lm_head.weight.data_ptr() == mod.model.embed_tokens.weight.data_ptr()) or bool(torch.equal(mod.lm_head.weight, mod.model.embed_tokens.weight))
        os.makedirs("/coc/flash10/ksingara3/compositionality-theory/experiments/results/e64", exist_ok=True)
        with open("/coc/flash10/ksingara3/compositionality-theory/experiments/results/e64/sanity_sana_gemma.txt", "a", encoding="utf-8") as fh:
            fh.write(f"missing_keys={info['missing_keys']}\nunexpected_keys={info['unexpected_keys']}\nmismatched={info['mismatched_keys']}\nlm_head tied to / equals embed_tokens: {tied}\ntokenizer: {snap}/tokenizer\n")
        if miss or info["unexpected_keys"] or not tied:
            raise SystemExit(f"SANITY FAIL: missing {miss[:5]} unexpected {info['unexpected_keys'][:5]} tied {tied}")
    elif "gemma" in name.lower():  # E64: Gemma-2 needs eager attention, bf16
        tok = AutoTokenizer.from_pretrained(name)
        mod = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, attn_implementation="eager").to(dev).eval()
    else:  # mamba: fp32
        tok = AutoTokenizer.from_pretrained(name)
        mod = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(dev).eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok, Wrap(mod, fam)


def cut(prompts, meta_pos):
    """Bidirectional models: sentence states from the prompt truncated after the period (no question visible)."""
    if FAM in ("t5", "llada"):
        return [p[:mp[1] + 1] for p, mp in zip(prompts, meta_pos)]
    return prompts


_extract0, _extract_sets0 = F.extract, C.extract_sets


def extract60(tok, mod, prompts, meta_pos, layers, dev, bs=32):
    return _extract0(tok, mod, cut(prompts, meta_pos), meta_pos, layers, dev, bs)


def extract_sets60(tok, mod, prompts, meta_pos, layers, dev, T1, T2, bs=32):
    return _extract_sets0(tok, mod, cut(prompts, meta_pos), meta_pos, layers, dev, T1, T2, bs)


# ------------------------------------------------------------------ question-state forward (answers + states)
@torch.no_grad()
def forward_q(tok, mod, dev, prompts, cand=None, layers=None):
    """Returns (cand logits (B, k) or None, {kind: {layer: (B, d) cpu}}).  Question state = last real token (llada: the [MASK])."""
    B = len(prompts)
    ar = torch.arange(B, device=dev)
    states = {}
    if FAM == "t5":
        enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
        last = enc["attention_mask"].sum(1) - 1
        dec = torch.full((B, 1), mod.config.decoder_start_token_id, device=dev)
        o = mod.m(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], decoder_input_ids=dec,
                  output_hidden_states=layers is not None)
        lg = o.logits[:, 0].float()
        if layers is not None:
            states["q"] = {li: o.encoder_hidden_states[li][ar, last].cpu() for li in layers}
            states["qdec"] = {li: o.decoder_hidden_states[li][:, 0].cpu() for li in layers}
    elif FAM == "llada":
        ids = []
        for p in prompts:
            t = tok(p)["input_ids"]
            if t and t[-1] == tok.eos_token_id:
                t = t[:-1]
            ids.append(t + [LLADA_MASK])
        Lm = max(map(len, ids))
        x = torch.full((B, Lm), tok.pad_token_id, dtype=torch.long); am = torch.zeros(B, Lm, dtype=torch.long)
        for i, t in enumerate(ids):
            x[i, :len(t)] = torch.tensor(t); am[i, :len(t)] = 1
        x, am = x.to(dev), am.to(dev)
        last = am.sum(1) - 1
        o = mod.m(input_ids=x, attention_mask=am, use_cache=False, output_hidden_states=layers is not None)
        lg = o.logits[ar, last].float()
        if layers is not None:
            states["q"] = {li: o.hidden_states[li][ar, last].cpu() for li in layers}
    else:
        enc = tok(prompts, padding=True, return_tensors="pt").to(dev)
        last = enc["attention_mask"].sum(1) - 1
        hs = mod.base_model(**enc).hidden_states
        lg = mod.get_output_embeddings()(hs[-1][ar, last]).float()
        if layers is not None:
            states["q"] = {li: hs[li][ar, last].cpu() for li in layers}
    if cand is not None:
        lg = torch.gather(lg, 1, torch.tensor(cand, device=dev)).cpu().numpy()
    return lg, states


def answer_logits60(tok, mod, dev, prompts, cand):
    return forward_q(tok, mod, dev, prompts, cand=cand)[0]


# ------------------------------------------------------------------ role transfer of a canonical-fitted figure probe
def transfer_pass(ctx):
    tok, mod, dev, store, Tcodes, idx, L = (ctx[k] for k in ("tok", "mod", "dev", "store", "Tcodes", "idx", "L"))
    layers = layer_list(L)
    rows = []
    for rel, st in store.items():
        fig, gnd, ph, Fa, Va = st["fig"], st["gnd"], np.array(st["ph"]), st["Fa"], st["Va"]
        N = len(fig)
        fresh = np.setdiff1d(np.arange(N), np.concatenate([Fa, Va]))
        Fc, Vc = Fa[ph[Fa] == 0], Va[ph[Va] == 0]
        Rc, Rv = fresh[ph[fresh] == 0], fresh[ph[fresh] == 1]
        need = np.concatenate([Fc, Vc, Rc, Rv])
        # question-state prompts (figure question) for the needed rows
        texts = [(st["canon"] if ph[i] == 0 else st["conv"]).format(x=fig[i], y=gnd[i]) for i in range(N)]
        Q = {}
        for b0 in range(0, len(need), 32):
            ii = need[b0:b0 + 32]
            _, sts = forward_q(tok, mod, dev, [st["head"] + fmt(texts[i], QUESTIONS[rel][0]) for i in ii], layers=layers)
            for kind, d in sts.items():
                for li, h in d.items():
                    Q.setdefault((kind, li), []).append((ii, h))
        X = {}
        for (kind, li), parts in Q.items():
            h0 = parts[0][1]
            M = torch.zeros(N, h0.shape[1], dtype=h0.dtype)
            for ii, h in parts:
                M[torch.tensor(ii)] = h
            X[(kind, li)] = M
        del Q
        for fs in ("whole", "period"):
            for li in layers:
                X[(fs, li)] = st["H"][(fs, li)]
        for (fs, li), Xs in sorted(X.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            pr = F.Probe(Xs, Fc, Vc, dev)
            for cname in ("phrase", "carrier"):
                T = Tcodes[(cname, li)]
                Tf, Tg = T[[idx[x] for x in fig]], T[[idx[x] for x in gnd]]
                sol = pr.solve(Tf[Fc], Tf[Vc])
                row = dict(rel=rel, layer=li, code=cname, state=fs, val_rec=sol["val"], alpha=sol["alpha"])
                for k, R in (("can", Rc), ("conv", Rv)):
                    row[f"rec_{k}"], row[f"role_{k}"] = F.score(pr.predict(Xs, R, sol), Tf[R], Tg[R])
                rows.append(row)
            del pr
        del X
        torch.cuda.empty_cache()
        print("transfer", rel, "done", flush=True)
    # selection on canonical validation nouns (E43 rule: whole below the last layer; period / question states any layer)
    sel = {}
    for fs in sorted({r["state"] for r in rows}):
        sc = {}
        for r in rows:
            if r["state"] == fs and (fs != "whole" or r["layer"] < L):
                sc.setdefault((r["layer"], r["code"]), []).append(r["val_rec"])
        sel[fs] = max(sc, key=lambda k: np.mean(sc[k]))
    return rows, {k: list(v) for k, v in sel.items()}


def make_pass2():
    def pass2(ctx):
        out = ctx["out"]
        rng = np.random.default_rng(ctx["seed"]); nouns = list(dict.fromkeys(E.NOUNS)); rng.shuffle(nouns)
        fit_n = nouns[:E.N_FIT]
        hl, code = ctx["sel_whole"]
        out["headline_layer"], out["headline_code"], out["family"] = int(hl), code, FAM
        out["task"] = C.task_success(ctx)
        nstar, Z, te, tr = C.pools(ctx, fit_n)
        Tm = ctx["Tcodes"][("carrier", int(hl))]
        out["ca"] = C.ca_pass(ctx, fit_n, hl, Tm[[ctx["idx"][n] for n in te + Z]])
        out["transfer_rows"], out["transfer_sel"] = transfer_pass(ctx)
        return out
    return pass2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outdir", default="results/e60")
    ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    FAM = family(a.model)
    E.ALPHAS = np.logspace(-3, 9, 25)
    F.load_lm = load60
    F.extract = extract60
    C.extract_sets = extract_sets60
    if FAM != "causal":
        C.answer_logits = answer_logits60
    # embed_bare of the bare nouns: no special tokens for the bidirectional models (no </s>, no BOS in the mean)
    _eb = F.embed_bare

    def embed_bare60(tok, mod, texts, layers, dev, bs=64):
        if FAM not in ("t5", "llada"):
            return _eb(tok, mod, texts, layers, dev, bs)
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
    r = F.run(a.model, a.seed, "cuda", fn, a.small, pass2=make_pass2())
    with open(fn + ".tmp", "w", encoding="utf-8") as f:
        json.dump(r, f)
    os.replace(fn + ".tmp", fn)
