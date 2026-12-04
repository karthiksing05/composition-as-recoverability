"""E62 Phase B for Pythia-6.9b: the E43 falsifier with edits switched on.
e43_falsifier.run() skips the edit pass for every model whose name contains "pythia" (do_edits default), so the
first E62 run of Pythia-6.9b wrote probe rows only (kept in results/e62/pythia_noedits/). This wrapper calls the same
run() with do_edits=True and the same settings as the script's __main__ block; nothing else changes."""
import argparse, json, os
import numpy as np
import e43_falsifier as F

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-6.9b")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--outdir", default="results/e62")
    a = ap.parse_args()
    F.E.ALPHAS = np.logspace(-3, 9, 25)
    os.makedirs(a.outdir, exist_ok=True)
    fn = os.path.join(a.outdir, f"{a.model.replace('/', '_')}_s{a.seed}.json")
    if not os.path.exists(fn):
        r = F.run(a.model, a.seed, "cuda", fn, False, do_edits=True)
        with open(fn + ".tmp", "w", encoding="utf-8") as f:
            json.dump(r, f)
        os.replace(fn + ".tmp", fn)
