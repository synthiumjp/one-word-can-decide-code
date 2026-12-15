r"""Equivalence check E-b (PLAN_A section 2): full 50k-step seed-2101 real-lexicon run of followup/train_grammar_nudge.py
(no nudge) vs the existing results/phase2/50pct_R_real_correct_seed_2101. Weights (max abs diff) and Zorro accuracies.
Output: results/followup/A_equiv/equivalence_Eb.json"""
import json
from pathlib import Path
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent.parent
new, old = ROOT / "results/followup/A_equiv/R_none_newscript_seed_2101", ROOT / "results/phase2/50pct_R_real_correct_seed_2101"
res = {}
for m in ("final_model", "best_model"):
    a, b = load_file(str(new / m / "model.safetensors")), load_file(str(old / m / "model.safetensors"))
    assert a.keys() == b.keys()
    res[f"{m}_max_abs_weight_diff"] = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
za, zb = json.load(open(new / "zorro_eval.json")), json.load(open(old / "zorro_eval.json"))
res["zorro_overall"] = {"new": za["overall_accuracy"], "old": zb["overall_accuracy"]}
pa = {p["paradigm"]: p["accuracy"] for p in za["paradigm_results"]}; pb = {p["paradigm"]: p["accuracy"] for p in zb["paradigm_results"]}
res["max_abs_paradigm_diff_points"] = 100 * max(abs(pa[k] - pb[k]) for k in pa)
res["overall_diff_points"] = 100 * (za["overall_accuracy"] - zb["overall_accuracy"])
res["bit_identical"] = res["final_model_max_abs_weight_diff"] == 0.0
res["pass"] = res["bit_identical"] or abs(res["overall_diff_points"]) <= 0.1
(ROOT / "results/followup/A_equiv/equivalence_Eb.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
