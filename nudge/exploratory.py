r"""POST HOC, exploratory analyses of the nudge grid (nudge/DEVIATIONS.md, "After the confirmatory analysis").

Written 8 Dec 2026, after nudge/analyze_grid.py had run once and an independent review had been seen. Nothing here
changes a confirmatory result; it adds the variants the review asked for.

E1  H1 without circularity. analyze_grid predicts with delta_obs, the change in log p(that) measured on the test items'
    own critical positions. Here the prediction uses (a) the nominal pilot doses frozen in PREREGISTRATION.md (Zorro
    object, applied uniformly to all 9 that-paradigms), and (b) leave-one-seed-out delta_obs. Also (c) "rest-only":
    the arm's margin with the critical-that term swapped back to the baseline's, i.e. what is left of dAcc once that's
    log p is restored. Same 45 cells, slope (OLS with intercept) and unfitted R2 as analyze_grid c4.
E2  Leakage into "that" from the control arms: delta_obs (nats, mean over seeds) per that-paradigm for placebo it/N,
    wrong-context that/V and the that/N top dose.
E3  H5 as a test against 0 (one-sample t over seeds, two-sided), raw and SLOR.
E5  Zorro object per-dose actual - predicted (own delta_obs), mean over seeds with t 95% CI, against +-5 points, as
    PREREGISTRATION.md section 6 describes (analyze_grid c11 reported the CI of actual dAcc instead).
E4  Benchmark-tuned arm per paradigm: mean dAcc over seeds, sorted; paradigm-mean gain; number of paradigms down > 1 pt.

Usage (Windows python 3.12):  py -3.12 nudge/exploratory.py  -> results/nudge/exploratory/exploratory.json
"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
G = ROOT / "results/nudge/grid"
OUT = ROOT / "results/nudge/exploratory"
S8 = list(range(2101, 2109))
DOSES = ["that_N_lambda_0.0003", "that_N_lambda_0.00045", "that_N_lambda_0.001", "that_N_lambda_0.003", "that_N_lambda_-0.5"]
NOMINAL = dict(zip(DOSES, [0.37, 0.56, 0.94, 1.77, -1.15]))   # PREREGISTRATION.md pilot table (0.00045 interpolated)


def bdir(s):
    for b in ("results/phase1_direct", "results/phase2"):
        d = ROOT / b / f"50pct_baseline_seed_{s}"
        if (d / "exposure_pairs.csv.gz").exists(): return d
    raise FileNotFoundError(s)


def cmask(a, b):
    ex = Counter(a) - Counter(b); m = []
    for t in a:
        if ex[t] > 0: m.append(True); ex[t] -= 1
        else: m.append(False)
    return np.array(m, bool)


def main():
    items = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
    pidx = pd.read_csv(ROOT / "results/exposure/paradigm_index.csv").set_index("paradigm")
    key = np.array([f"{x['bench']}/{x['paradigm']}" for x in items]); N = len(items)
    pars = sorted(set(key)); sl = {p: np.where(key == p)[0] for p in pars}
    tp = [p for p in pars if pidx.loc[p, "class"] == "critical-token" and pidx.loc[p, "critical_word"] == "that"]
    assert len(tp) == 9
    side = {p: float(np.sign(pidx.loc[p, "D"])) for p in tp}
    tid = json.load(open(ROOT / "phase1/tokenizer/tokenizer.json", encoding="utf-8"))["model"]["vocab"]["that"]
    uni = np.load(ROOT / "results/exposure/robustness/unigram_50pct.npz")["logprob"]

    z0 = np.load(bdir(2101) / "exposure_tokens.npz")
    sp = lambda a, ln: np.split(a, np.cumsum(ln)[:-1])
    gi, bi = sp(z0["good_ids"].astype(np.int64), z0["good_len"]), sp(z0["bad_ids"].astype(np.int64), z0["bad_len"])
    mg = np.concatenate([cmask(g.tolist(), b.tolist()) & (g == tid) for g, b in zip(gi, bi)])
    mb = np.concatenate([cmask(b.tolist(), g.tolist()) & (b == tid) for g, b in zip(gi, bi)])
    gx, bx = np.repeat(np.arange(N), z0["good_len"]), np.repeat(np.arange(N), z0["bad_len"])
    k = np.bincount(gx[mg], minlength=N) - np.bincount(bx[mb], minlength=N)
    ug = np.where(np.isfinite(uni), uni, 0.0)
    u = np.array([ug[g].sum() for g in gi]) - np.array([ug[b].sum() for b in bi])

    cache = {}
    def load(d):
        d = Path(d)
        if d not in cache:
            m = pd.read_csv(d / "exposure_pairs.csv.gz")["margin"].values.astype(float)
            z = np.load(d / "exposure_tokens.npz")
            assert np.array_equal(z["good_ids"], z0["good_ids"]) and np.array_equal(z["bad_ids"], z0["bad_ids"])
            gl, bl = z["good_lp"].astype(float), z["bad_lp"].astype(float)
            tsum = np.bincount(gx[mg], gl[mg], N) + np.bincount(bx[mb], bl[mb], N)
            tcnt = np.bincount(gx[mg], minlength=N) + np.bincount(bx[mb], minlength=N)
            signed = np.bincount(gx[mg], gl[mg], N) - np.bincount(bx[mb], bl[mb], N)
            cache[d] = (m, tsum, tcnt, signed)
        return cache[d]
    acc = lambda m, p: float(np.mean(m[sl[p]] > 0))

    def dobs(arm_d, base_d, p):
        a, b = load(arm_d), load(base_d); i = sl[p][k[sl[p]] != 0]
        return a[1][i].sum() / a[2][i].sum() - b[1][i].sum() / b[2][i].sum()

    def pred(mb_, d, p):
        m = mb_[sl[p]]; return float(np.mean(m + d * k[sl[p]] > 0) - np.mean(m > 0))

    def fit(P, A):
        a, p = A.mean(1).ravel(), P.mean(1).ravel()
        slope = float(np.cov(p, a, bias=True)[0, 1] / np.var(p)) if np.var(p) > 0 else float("nan")
        return {"slope": slope, "r2_unfitted": float(1 - np.sum((a - p) ** 2) / np.sum((a - a.mean()) ** 2)),
                "mean_abs_points": float(100 * np.abs(p).mean())}

    # E1
    A, Pown, Pnom, Ploo, Rest = (np.zeros((5, 8, 9)) for _ in range(5))
    for ai, arm in enumerate(DOSES):
        D = np.array([[dobs(G / f"{arm}_seed_{s}", bdir(s), p) for p in tp] for s in S8])
        for si, s in enumerate(S8):
            ma, ms, mbm = load(G / f"{arm}_seed_{s}")[0], load(G / f"{arm}_seed_{s}")[3], load(bdir(s))[0]
            restm = ma - ms + load(bdir(s))[3]
            loo = np.delete(D, si, 0).mean(0)
            for pi, p in enumerate(tp):
                A[ai, si, pi] = acc(ma, p) - acc(mbm, p)
                Pown[ai, si, pi] = pred(mbm, D[si, pi], p); Pnom[ai, si, pi] = pred(mbm, NOMINAL[arm], p)
                Ploo[ai, si, pi] = pred(mbm, loo[pi], p); Rest[ai, si, pi] = acc(restm, p) - acc(mbm, p)
    e1 = {"own_delta (= analyze_grid H1)": fit(Pown, A), "nominal_pilot_dose": fit(Pnom, A), "leave_seed_out_delta": fit(Ploo, A),
          "actual_mean_abs_points": float(100 * np.abs(A.mean(1)).mean()),
          "rest_only_mean_abs_points": float(100 * np.abs(Rest.mean(1)).mean()),
          "per_paradigm_actual_over_predicted_own": {p: [float(A.mean(1)[d, pi] / Pown.mean(1)[d, pi]) if abs(Pown.mean(1)[d, pi]) > 1e-9 else None
                                                         for d in range(5)] for pi, p in enumerate(tp)}}
    # E5
    zo = tp.index("zorro/filler-gap-wh_question_object")
    e5 = {}
    for ai, arm in enumerate(DOSES):
        d = 100 * (A[ai, :, zo] - Pown[ai, :, zo]); ci = stats.t.interval(.95, 7, d.mean(), stats.sem(d))
        e5[arm] = {"mean_points": float(d.mean()), "ci95": [float(ci[0]), float(ci[1])], "ci_within_pm5": bool(ci[0] > -5 and ci[1] < 5)}
    # E2
    e2 = {}
    for arm in ("placebo_it_N", "wrongctx_that_V", "that_N_lambda_0.003"):
        e2[arm] = {p: float(np.mean([dobs(G / f"{arm}_seed_{s}", bdir(s), p) for s in S8])) for p in tp}
    # E3
    e3 = {}
    for score in ("raw", "slor"):
        v = []
        for s in S8:
            ma, mbm = load(G / f"placebo_it_N_seed_{s}")[0], load(bdir(s))[0]
            if score == "slor": ma, mbm = ma - u, mbm - u
            v.append(100 * np.mean([side[p] * (acc(ma, p) - acc(mbm, p)) for p in tp]))
        t = stats.ttest_1samp(v, 0)
        e3[score] = {"mean_points": float(np.mean(v)), "ci95": [float(x) for x in stats.t.interval(.95, 7, np.mean(v), stats.sem(v))],
                     "p_two_sided_vs_0": float(t.pvalue)}
    # E4
    bt = {p: float(100 * np.mean([acc(load(G / f"benchtuned_ANY_seed_{s}")[0], p) - acc(load(bdir(s))[0], p) for s in S8])) for p in pars}
    o = sorted(bt.items(), key=lambda x: -x[1])
    e4 = {"paradigm_mean_points": float(np.mean(list(bt.values()))), "n_down_gt_1": int(sum(v < -1 for v in bt.values())),
          "n_up_gt_1": int(sum(v > 1 for v in bt.values())), "top": o[:6], "bottom": o[-6:], "all": bt}

    res = {"note": __doc__.split("Usage")[0].strip(), "E1_h1_variants": e1, "E2_delta_that_nats": e2, "E3_placebo_vs_0": e3, "E4_benchtuned": e4, "E5_zorro_object_actual_minus_predicted": e5}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "exploratory.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in e1.items() if k != "per_paradigm_actual_over_predicted_own"}, indent=1))
    print("E2", json.dumps(e2, indent=1)); print("E3", e3)
    print("E5", json.dumps(e5))
    print("E4 mean %.2f down>1 %d up>1 %d" % (e4["paradigm_mean_points"], e4["n_down_gt_1"], e4["n_up_gt_1"]), e4["top"][:3])


if __name__ == "__main__":
    main()
