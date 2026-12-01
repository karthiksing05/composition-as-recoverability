"""E47 scatter: logged kappa against logged test-time effect, one marker per family.
Reads notes/audit/E47_table.csv (built by e47_build.py); writes notes/audit/figs/fig_e47.png."""
import csv, os
import numpy as np
import figstyle as S
import matplotlib.pyplot as plt

ROOT = "/coc/flash10/ksingara3/compositionality-theory"
rows = list(csv.DictReader(open(os.path.join(ROOT, "notes/audit/E47_table.csv"), encoding="utf-8")))
assert len(rows) >= 8
FAM = {"glyph networks": ("o", S.BLUE), "recursive composers": ("s", S.GREEN), "image encoders": ("^", S.ORANGE),
       "diffusion models": ("D", S.PURPLE), "language models": ("v", S.RED)}
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.plot([-0.1, 1.05], [-0.1, 1.05], color=S.LGREY, lw=0.8, zorder=0)
for fam, (m, c) in FAM.items():
    for enc in (False, True):
        r = [x for x in rows if x["family"] == fam and ((x["subfamily"] == "text encoders") == enc)]
        if not r:
            continue
        k = np.array([float(x["kappa"]) for x in r])
        e = np.array([float(x["effect"]) for x in r])
        lab = fam + (" (text encoders)" if enc else "")
        ax.scatter(k, e, marker=m, s=22, linewidths=0.8, edgecolors=c, facecolors="none" if enc else c, alpha=0.85, label=lab)
ax.set_xlabel(r"$\kappa$ (role transfer for language models; probe $R^2$ for recursive composers)")
ax.set_ylabel("logged test-time effect")
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(-0.75, 1.05)
ax.legend(loc="lower right", ncol=1)
S.ygrid(ax)
out = os.path.join(ROOT, "notes/audit/figs/fig_e47.png")
fig.savefig(out, dpi=200)
print("wrote", out, len(rows), "rows")
