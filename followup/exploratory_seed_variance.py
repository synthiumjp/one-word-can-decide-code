r"""POST HOC, exploratory (not in PLAN_B): is the seed-to-seed spread of balanced accuracy in the 20 masked baselines
a property of the models or measurement noise? Reads only set 'base' (already read by the power check) and the
baselines' own exposure scores of Zorro filler-gap object items.

  split-half reliability across seeds: correlation over the 20 baselines between balanced accuracy on two item halves
    (odd/even quadruples; familiar/held-out; what/who), Spearman-Brown corrected for odd/even
  seed SD of: balanced accuracy, unbalanced accuracy (same items), and ordinary Zorro filler-gap object accuracy
Output: results/followup/B_analysis/exploratory_seed_variance.json
"""
import csv, gzip, importlib.util, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("ab", ROOT / "followup/analyze_B.py")
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
names = ab.base_names(ab.S20)
dirs = [ROOT / ("results/phase1_direct/50pct_baseline_seed_%d" % s if s <= 2108 else "results/nudge/grid/baseline_seed_%d" % s) for s in ab.S20]
bal = np.array([ab.xvec(n, "balanced") for n in names]) / 100          # (20, 4000) 0/1
unb = np.array([ab.xvec(n, "unbalanced") for n in names])
idx = np.arange(4000)
r = lambda a, b: float(np.corrcoef(a, b)[0, 1])
halves = {"odd_even": (idx % 2 == 0, idx % 2 == 1), "familiar_heldout": (ab.VOC == "familiar", ab.VOC == "heldout"),
          "what_who": (np.isin(ab.CELL, [0, 1]), np.isin(ab.CELL, [2, 3]))}
res = {"note": "POST HOC exploratory", "per_seed_balanced": (100 * bal.mean(1)).round(2).tolist()}
for k, (a, b) in halves.items():
    rr = r(bal[:, a].mean(1), bal[:, b].mean(1))
    res[f"r_{k}"] = rr
    if k == "odd_even":
        res["spearman_brown_odd_even"] = 2 * rr / (1 + rr)
zo = []
for d in dirs:
    with gzip.open(d / "exposure_pairs.csv.gz", "rt", encoding="utf-8") as f:
        v = [float(x["margin"]) > 0 for x in csv.DictReader(f) if x["paradigm"] == "filler-gap-wh_question_object"]
    zo.append(100 * np.mean(v))
res["seed_sd_points"] = {"balanced": float((100 * bal.mean(1)).std(ddof=1)), "unbalanced_same_items": float(unb.mean(1).std(ddof=1)),
                         "zorro_filler_gap_object": float(np.std(zo, ddof=1))}
res["means"] = {"balanced": float(100 * bal.mean()), "unbalanced": float(unb.mean()), "zorro_filler_gap_object": float(np.mean(zo))}
res["r_balanced_vs_zorro_object_over_seeds"] = r(bal.mean(1), np.array(zo))
# sampling noise alone: binomial SD of a 4000-item accuracy at the observed mean
p = bal.mean(); res["binomial_sd_points_4000_items"] = float(100 * np.sqrt(p * (1 - p) / 4000))
out = ROOT / "results/followup/B_analysis/exploratory_seed_variance.json"
out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
