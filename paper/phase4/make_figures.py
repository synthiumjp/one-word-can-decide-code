"""Figure 1 of the Phase 4 draft: actual vs shift-predicted accuracy change (45 cells; results/nudge/grid_analysis/h1_cells.csv).
Run: py -3.12 paper/phase4/make_figures.py  -> paper/phase4/figure1.png"""
import json
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent.parent
df = pd.read_csv(ROOT / "results/nudge/grid_analysis/h1_cells.csv")
side = json.load(open(ROOT / "results/nudge/grid_analysis/results.json"))["side"]
h1 = json.load(open(ROOT / "results/nudge/grid_analysis/results.json"))["H1"]["raw"]
df["good"] = df["paradigm"].map(lambda p: side[p] > 0)
fig, ax = plt.subplots(figsize=(4.2, 4.0), dpi=200)
lim = 20
ax.plot([-lim, lim], [-lim, lim], ls="--", lw=1, color="#9c9c9c", zorder=1)
ax.axhline(0, color="#e0e0e0", lw=0.8, zorder=0); ax.axvline(0, color="#e0e0e0", lw=0.8, zorder=0)
for good, col, mk, lab in ((True, "#257de0", "o", "that in grammatical sentence (7 paradigms)"),
                           (False, "#f47230", "s", "that in ungrammatical sentence (2 paradigms)")):
    d = df[df.good == good]
    ax.scatter(100 * d.predicted, 100 * d.actual, s=26, marker=mk, color=col, edgecolor="white", linewidth=0.8, label=lab, zorder=3)
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.set_xlabel("Predicted accuracy change from the shift in log p(that) (points)", fontsize=7.5, color="#191919")
ax.set_ylabel("Actual accuracy change (points)", fontsize=7.5, color="#191919")
ax.tick_params(labelsize=7, colors="#666666")
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#9c9c9c")
ax.text(-lim + 1, lim - 2, f"slope {h1['slope']:.2f} [{h1['slope_ci95'][0]:.2f}, {h1['slope_ci95'][1]:.2f}]\nR² vs identity {h1['r2_unfitted_identity']:.2f}",
        fontsize=7, color="#191919", va="top")
ax.legend(fontsize=6.3, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(ROOT / "paper/phase4/figure1.png"); print("ok", len(df))
