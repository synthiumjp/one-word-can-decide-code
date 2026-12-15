"""Figure 2 of the Phase 4 draft: seed variation in Study 3 (20 masked baselines, which differ only in seed).
Balanced accuracy, each ordinary pair, and the two ordinary pairs averaged, per seed.
Data: results/followup/B_analysis/exploratory_seed_variance_pairs.json (post hoc, exploratory).
Run: py -3.12 paper/phase4/make_figure2.py  -> paper/phase4/latex/figure2.png"""
import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent.parent
r = json.load(open(ROOT / "results/followup/B_analysis/exploratory_seed_variance_pairs.json"))
cols = [("balanced", "Balanced\nquadruple"), ("nogap_pair", "Pair A\n(that\ncorrect)"),
        ("gap_pair", "Pair B\n(what/who\ncorrect)"), ("unbalanced", "A and B\naveraged")]
V = {k: np.array(r[k]["per_seed"]) for k, _ in cols}
fig, ax = plt.subplots(figsize=(3.3, 2.5), dpi=220)
ax.axhline(50, color="#e0e0e0", lw=0.8, zorder=0)
ink, grey = "#191919", "#9c9c9c"
for s in range(len(V["balanced"])):   # one seed: its two ordinary pairs, joined
    ax.plot([1, 2], [V["nogap_pair"][s], V["gap_pair"][s]], color="#c8c8c8", lw=0.6, zorder=1)
rng = np.random.default_rng(0)
for x, (k, _) in enumerate(cols):
    j = rng.uniform(-0.06, 0.06, len(V[k]))
    ax.scatter(x + j * (x not in (1, 2)), V[k], s=14, color="#257de0", edgecolor="white", linewidth=0.6, zorder=3)
    ax.text(x, 100.5, f"SD {V[k].std(ddof=1):.1f}", ha="center", va="bottom", fontsize=6.3, color=ink)
ax.set_xticks(range(4)); ax.set_xticklabels([c[1] for c in cols], fontsize=6.3, color=ink)
ax.set_xlim(-0.5, 3.5); ax.set_ylim(20, 100)
ax.set_ylabel("Accuracy (%), one dot per seed", fontsize=7, color=ink)
ax.tick_params(axis="y", labelsize=6.5, colors="#666666"); ax.tick_params(axis="x", length=0)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color(grey)
fig.tight_layout(); fig.savefig(ROOT / "paper/phase4/latex/figure2.png"); print("ok")
