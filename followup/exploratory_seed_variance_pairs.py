r"""POST HOC, exploratory (not in PLAN_B; added 15 Dec 2026 after external reviews). Follows
exploratory_seed_variance.py: the ordinary-pair figure there (52.1%, seed SD 1.4) averages the two ordinary pairs, in
which *that* and *what/who* have opposite roles, so a word preference could cancel in the average. This reports each
pair separately across the same 20 masked baselines (set 'base', already read).
  nogap_pair: rows 1 vs 4 (that ... boat  vs  what ... boat), the grammatical sentence has *that*
  gap_pair:   rows 2 vs 3 (what ... use   vs  that ... use),  the grammatical sentence has *what/who*
Output: results/followup/B_analysis/exploratory_seed_variance_pairs.json
"""
import importlib.util, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("ab", ROOT / "followup/analyze_B.py")
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
names = ab.base_names(ab.S20)
res = {"note": "POST HOC exploratory", "seeds": ab.S20}
per = {}
for k in ("balanced", "unbalanced", "nogap_pair", "gap_pair"):
    m = np.array([ab.xvec(n, k) for n in names], float).mean(1)
    m = m * (100 if m.max() <= 1.0 else 1)
    per[k] = m
    res[k] = {"mean": float(m.mean()), "seed_sd": float(m.std(ddof=1)), "min": float(m.min()), "max": float(m.max()),
              "per_seed": m.round(2).tolist()}
c = lambda a, b: float(np.corrcoef(per[a], per[b])[0, 1])
res["r_over_seeds"] = {"nogap_vs_gap": c("nogap_pair", "gap_pair"), "balanced_vs_nogap": c("balanced", "nogap_pair"),
                       "balanced_vs_gap": c("balanced", "gap_pair"), "balanced_vs_unbalanced": c("balanced", "unbalanced")}
out = ROOT / "results/followup/B_analysis/exploratory_seed_variance_pairs.json"
out.write_text(json.dumps(res, indent=1)); print(json.dumps({k: (v if k != "seeds" else "...") for k, v in res.items()}, indent=1))
