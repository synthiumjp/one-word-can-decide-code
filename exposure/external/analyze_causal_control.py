r"""Causal positive control of the audit screen: implements exposure/external/CAUSAL_CONTROL_PLAN.md as written.

Inputs: results/nudge/causal/<arm>_seed_<s>/exposure_pairs.csv.gz + exposure_tokens.npz (score_external.py --causal),
arms causal_baseline, causal_that_N, causal_benchtuned_low, causal_benchtuned_high, seeds 2101-2104.
Uses analyze_audit.analyze_pair unchanged, with the in-house unigram table (same tokenizer and corpus).

1. each arm vs causal_baseline, seed-matched, n = 4: class and measures
2. each arm vs causal_baseline at n = 1: 4 seed-matched and 16 all-pairs comparisons; class shares
3. null: causal_baseline seed vs seed, 12 ordered pairs, n = 1
Readings (fixed in the plan): "detects word shifts in causal LMs" if every arm with gain >= 1 point is "word-shift" at
n = 4; "usable at n = 1" if, among n = 1 comparisons (all-pairs, pooled over the 3 arms; the plan does not say pooled or
per arm, so per arm is also reported) with gain >= 1 point, >= 50% are "word-shift" and
<= 10% are "structural".

Usage (Windows python 3.12):  py -3.12 exposure/external/analyze_causal_control.py -> results/exposure/external/causal_control/
"""
import itertools, json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "exposure/external"))
import analyze_audit as AA

C = ROOT / "results/nudge/causal"
OUT = ROOT / "results/exposure/external/causal_control"
SEEDS = [2101, 2102, 2103, 2104]
ARMS = ["causal_that_N", "causal_benchtuned_low", "causal_benchtuned_high"]
run = lambda arm, s: str(C / f"{arm}_seed_{s}")


def brief(r):
    return {"class": r["class"], "gain": r["D1"]["overall_all_points"], "blimp": r["D1"]["blimp_points"], "zorro": r["D1"]["zorro_points"],
            "R2crit": r["D2"]["r2_critical_forward"], "D3": r["D3"]["mean_points"], "D4": r["D4"]["mean_points"],
            "rest": r["D5"]["rest_gain_points"], "slor": r["D5"]["slor_gain_points"],
            "A1": r["A1"], "A2": r["A2"], "A3": r["A3"], "structural_criterion": r["structural_criterion"]}


def shares(rs):
    g = [r for r in rs if r["gain"] >= 1]
    cl = Counter(r["class"] for r in rs); cg = Counter(r["class"] for r in g)
    return {"n": len(rs), "classes": dict(cl), "n_gain_ge_1": len(g), "classes_gain_ge_1": dict(cg),
            "share_word_shift_gain_ge_1": cg["word-shift"] / len(g) if g else None,
            "share_structural_gain_ge_1": cg["structural"] / len(g) if g else None}


def main():
    items = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
    pidx = pd.read_csv(ROOT / "results/exposure/paradigm_index.csv").set_index("paradigm")
    lp = np.load(AA.INH_UNI)["logprob"]
    pair = lambda P, B: brief(AA.analyze_pair("cc", {"P": P, "B": B}, items, pidx, lp)[0])
    B = [run("causal_baseline", s) for s in SEEDS]
    res = {"plan": "exposure/external/CAUSAL_CONTROL_PLAN.md", "n4": {}, "n1_matched": {}, "n1_allpairs": {}, "null": {}}
    for arm in ARMS:
        res["n4"][arm] = pair([run(arm, s) for s in SEEDS], B)
        m = [pair([run(arm, s)], [run("causal_baseline", s)]) for s in SEEDS]
        a = [pair([run(arm, s)], [run("causal_baseline", t)]) for s in SEEDS for t in SEEDS]
        res["n1_matched"][arm] = {"summary": shares(m), "runs": m}
        res["n1_allpairs"][arm] = {"summary": shares(a), "runs": a}
        r = res["n4"][arm]
        print(f"{arm:24s} n4 {r['class']:10s} gain {r['gain']:+.2f} (blimp {r['blimp']:+.2f} zorro {r['zorro']:+.2f}) R2crit {r['R2crit']:+.3f} "
              f"D3 {r['D3']:+.2f} D4 {r['D4']:+.2f} rest {r['rest']:+.2f}  | n1 all-pairs {res['n1_allpairs'][arm]['summary']['classes']}")
    nl = [pair([run("causal_baseline", s)], [run("causal_baseline", t)]) for s, t in itertools.permutations(SEEDS, 2)]
    res["null"] = {"summary": shares(nl), "runs": nl,
                   "gain_sd": float(np.std([r["gain"] for r in nl], ddof=1)), "gain_max": float(max(r["gain"] for r in nl))}
    print("null seed-vs-seed", res["null"]["summary"]["classes"], "gain sd %.2f max %.2f" % (res["null"]["gain_sd"], res["null"]["gain_max"]))
    with_gain = [a for a in ARMS if res["n4"][a]["gain"] >= 1]
    pooled = [r for a in ARMS for r in res["n1_allpairs"][a]["runs"]]
    ps = shares(pooled)
    res["readings"] = {
        "arms_with_gain_ge_1_at_n4": with_gain,
        "detects_word_shifts_causal": bool(with_gain) and all(res["n4"][a]["class"] == "word-shift" for a in with_gain),
        "n1_pooled_over_arms": ps,
        "usable_at_n1": bool(ps["n_gain_ge_1"]) and ps["share_word_shift_gain_ge_1"] >= 0.5 and ps["share_structural_gain_ge_1"] <= 0.10}
    print("readings", json.dumps(res["readings"], default=str))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "causal_control.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
