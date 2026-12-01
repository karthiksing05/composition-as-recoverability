"""Usage: f1_lm.py MODEL (one model per run, writes results/f1/f1_lm_<model>.json).
F1 (PLAN_R9): phi-4 and Pythia-1.4b on 'a car to the left of a bus' / 'a bus to the right of a car'.
Prompt = E33's (e33_lm_controls.run: same rng draws in the same order, four demonstrations from fitting nouns, relation 'left',
question 'Which object is on the left?'); answer = " car" vs " bus" continuation log-probabilities after 'Answer: the' (e9_behavior.seq_logprob).
Writes results/f1/f1_lm.json."""
import json, os, sys
import numpy as np, torch
import e4_pretrained as E
from e7_roles import PAIRS
from e9_behavior import QUESTIONS, item, fmt, N_DEMO, seq_logprob
from case_lm import load_lm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "f1")
os.makedirs(OUT, exist_ok=True)
REL, FIG, GND, SEED = "left", "car", "bus", 0


def head_of(seed):
    rng = np.random.default_rng(seed)
    nouns = list(dict.fromkeys(E.NOUNS)); rng.shuffle(nouns)
    fit_n, val_n, fr_n = nouns[:E.N_FIT], nouns[E.N_FIT:E.N_FIT + E.N_VAL], nouns[E.N_FIT + E.N_VAL:E.N_FIT + E.N_VAL + E.N_FRESH]
    for rel in PAIRS:
        def sample(ns, k):
            prs = [(x, y) for x in ns for y in ns if x != y]
            return [prs[i] for i in rng.choice(len(prs), min(k, len(prs)), replace=False)]
        sample(fit_n, 3000); sample(val_n, 600); sample(fr_n, 1000)
        dn = rng.choice(fit_n, 2 * N_DEMO, replace=False)
        demo = [fmt(*item(rel, dn[2 * k], dn[2 * k + 1], p, q)[:2]) + f" {item(rel, dn[2 * k], dn[2 * k + 1], p, q)[2]}\n\n"
                for k, (p, q) in enumerate([(p, q) for p in (0, 1) for q in (0, 1)])]
        head = "Read each sentence and answer the question with one object.\n\n" + "".join(demo[i] for i in rng.permutation(len(demo)))
        if rel == REL:
            return head, dict(car_split=("fit" if "car" in fit_n else "val" if "car" in val_n else "fresh" if "car" in fr_n else "other"),
                              bus_split=("fit" if "bus" in fit_n else "val" if "bus" in val_n else "fresh" if "bus" in fr_n else "other"),
                              demo_nouns=[str(d) for d in dn])


head, info = head_of(SEED)
print(info, flush=True)
out = dict(rel=REL, seed=SEED, prompt_head=head, nouns_info=info, models={})
canon, conv = PAIRS[REL]
dev = "cuda"
for name in sys.argv[1:] or ("EleutherAI/pythia-1.4b", "microsoft/phi-4"):
    tok, mod = load_lm(name, dev)
    rows = []
    for phr, tm in (("canonical", canon), ("converse", conv)):
        sent = tm.format(x=FIG, y=GND)
        prompt = head + fmt(sent, QUESTIONS[REL][0])
        lf = float(seq_logprob(tok, mod, [prompt], [" " + FIG], dev)[0]); lg = float(seq_logprob(tok, mod, [prompt], [" " + GND], dev)[0])
        rows.append(dict(phrasing=phr, sentence=sent, question=QUESTIONS[REL][0], prompt_tail=fmt(sent, QUESTIONS[REL][0]),
                         logp_car=lf, logp_bus=lg, answer=FIG if lf > lg else GND, correct=bool(lf > lg)))
        print(name, rows[-1], flush=True)
    out["models"][name] = rows
    del mod; torch.cuda.empty_cache()
json.dump(out, open(f"{OUT}/f1_lm_{name.split(chr(47))[-1]}.json", "w", encoding="utf-8"), indent=1)
