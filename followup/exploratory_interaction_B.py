r"""POST HOC, exploratory (not in PLAN_B; requested by an internal review of draft v0.5, 10 Dec 2026).
Balanced accuracy thresholds the per-quadruple interaction I = S(nn)+S(fg)-S(ng)-S(fn) (nats). Does the seed spread
of balanced accuracy reflect seed differences in I itself, or small shifts of an I distribution centred near 0?
And how do the HB1 nudge arms move I in nats? Reads only already-scored outputs (sets base and N).
Output: results/followup/B_analysis/exploratory_interaction.json
"""
import importlib.util, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("ab", ROOT / "followup/analyze_B.py")
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)

names = ab.base_names(ab.S20)
I = np.array([ab.xvec(n, "interaction_nats") for n in names])          # (20, 4000)
acc = (I > 0).mean(1) * 100
mean_I = I.mean(1)
res = {"note": "POST HOC exploratory",
       "baselines": {
           "per_seed_mean_I_nats": mean_I.round(3).tolist(),
           "per_seed_median_I_nats": np.median(I, 1).round(3).tolist(),
           "per_seed_item_sd_I_nats": I.std(1).round(3).tolist(),
           "seed_mean_of_mean_I": float(mean_I.mean()), "seed_sd_of_mean_I": float(mean_I.std(ddof=1)),
           "mean_item_sd_within_seed": float(I.std(1).mean()),
           "share_items_abs_I_below_0.5": float((np.abs(I) < .5).mean()),
           "r_mean_I_vs_balanced_acc": float(np.corrcoef(mean_I, acc)[0, 1]),
           "seed_sd_of_mean_I_in_item_sd_units": float(mean_I.std(ddof=1) / I.std(1).mean())}}
hb1 = {}
for arm, seeds in (("benchtuned_ANY", ab.S8), ("wrongctx_that_V", ab.S8), ("that_N_lambda_0.003", ab.S20)):
    meth = [f"N__{arm}_seed_{s}" for s in seeds]
    c = ab.contrast(meth, ab.base_names(seeds), "interaction_nats")
    hb1[arm] = {k: c[k] for k in ("n_pairs", "gain", "ci95_seeds", "ci95_words") if k in c}
    hb1[arm]["paired_seed_sd"] = float(np.std(c["per_pair"], ddof=1))
res["HB1_arms_interaction_nats"] = hb1
fam = {"causal_gpt2": [f"C__causal_baseline_seed_{s}" for s in range(2101, 2105)],
       "fleeting_memory": [f"P__fm10_nomask_s{s}" for s in ab.FMS], "pythia_ppt": [f"P__pp_baseline_s{s}" for s in ab.PPS]}
res["other_families_balanced_per_seed"] = {f: [round(float(ab.xvec(n, "balanced").mean()), 2) for n in v] for f, v in fam.items()}
out = ROOT / "results/followup/B_analysis/exploratory_interaction.json"
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
