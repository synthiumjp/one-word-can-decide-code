r"""Confirmatory analysis of the nudge study (implements nudge/PREREGISTRATION.md section 6 as written).

Usage (Windows python 3.12; needs numpy, scipy, pandas):
  py -3.12 nudge/analyze_grid.py                         # real grid -> results/nudge/grid_analysis/
  py -3.12 nudge/analyze_grid.py --mock DIR --out OUT    # test on a mock grid (symlinks named as manifest runs)
The real run refuses (SystemExit) unless all 96 manifest runs in results/nudge/grid/ have exposure_pairs.csv.gz.
One look only (protocol section 7): run it once the whole grid is complete.

Inputs: results/nudge/grid/<run>/{exposure_pairs.csv.gz, exposure_tokens.npz, zorro_eval.json} for the 96 runs of
nudge/grid_manifest.csv; Study 1 baselines 2101-2108 (results/phase1_direct or results/phase2 /50pct_baseline_seed_<s>)
and the 8 legacy real-lexicon models (50pct_real_lambda_0.5_seed_<s>); exposure/items.json; paradigm classes from
results/exposure/paradigm_index.csv; unigram table results/exposure/robustness/unigram_50pct.npz.

What is computed (all per-seed, paired against the same-seed baseline):
  delta_obs(p)  mean log p(that) over that's CRITICAL positions (token-multiset excess, both members) in paradigm p, arm minus baseline (as nudge/pilot_doses.py).
  predicted(p)  acc_base(margin + delta_obs * k) - acc_base(margin), k = count(that in good critical tokens) -
                count(that in bad critical tokens) (as exposure/dose_response.py); k = 0 pairs unchanged (kept in the accuracy).
  H1  OLS of mean-over-seeds actual dAcc on mean-over-seeds predicted over 5 doses x 9 that-paradigms (45 cells);
      seed-bootstrap CI of the slope; unfitted R2 against the identity line.
  H2  four one-sided paired t-tests over seeds (good-side 7 / bad-side 2 paradigm group means, top and negative dose), Holm.
  H3  per-seed (N-V) difference of (that/N - that/V) dAcc between noun-context and verb-context paradigm groups.
  H4  paired TOST (+-2 points) on the per-seed mean dAcc over the 17 order-only paradigms, top dose, 20 seeds.
  H5  paired TOST (+-2 points) on the per-seed side-signed mean dAcc over the 9 that-paradigms, placebo it/N.
  Secondary: share of the real-lexicon gain (nearest-+0.54 dose, two-sided arm); benchmark-tuned arm overall gains.
Every result is reported under two scores: "raw" (the model margin; the confirmatory one) and "slor" (margin minus the
unigram log-probability-sum margin, as exposure/robustness_freq.py, unigram_50pct table). Decisions use raw only.

Choices where the protocol is silent (also written into results.json["choices"]):
  c1  Seeds. H1, H2, H3, H5 and the secondaries use the 8 seeds 2101-2108 (the only seeds the arms have); H4 uses the 20 seeds
      2101-2120 of the top-dose arm against the 20 baselines (2101-2108 existing + 2109-2120 grid). H2's top-dose test does
      not use the extra 12 seeds.
  c2  Accuracy is mean(margin > 0) (ties count as wrong), as in analyze_exposure.py. Delta-acc is in accuracy fractions in
      the regressions and in points (x100) for the equivalence margins and reporting.
  c3  delta_obs and predicted(p) are computed per seed (that seed's arm vs that seed's baseline), then averaged over seeds
      for the H1 cells. Dose positions: every position whose token id is that's id (vocab of phase1/tokenizer) in pairs of
      paradigm p with k != 0, both members pooled (dose_response.py "pooled").
  c4  H1 regression has an intercept (ordinary least squares slope). The slope CI is a percentile 95% interval from 10000
      bootstrap resamples of the 8 seeds (the same seed indices for all 45 cells; resample seed-level actual and predicted
      then average), rng seed 0. "Excludes 0" and "within [0.5, 1.5]" are tested on that interval. A degenerate fit
      (no variance in predicted) gives slope NaN and H1 not supported. Unfitted R2 = 1 - SSE(actual - predicted)/SST(actual
      about its mean) over the 45 cells. Slope through the origin and Pearson r are reported descriptively.
  c5  H2 groups: good-side = the 7 that-paradigms with D > 0 (that in the grammatical member), bad-side = the 2 with D < 0
      (wh_vs_that_with_gap, ..._long_distance). Test per seed on the group mean dAcc (unsigned). One-sided paired t-test of
      the per-seed group means against 0 (paired = vs same-seed baseline). Holm over the 4 tests at alpha .05; H2 is
      supported if all four adjusted p < .05.
  c6  H3: noun-context group = 4 named paradigms (zorro filler-gap object, subject; blimp wh_questions_object_gap,
      wh_questions_subject_gap); verb-context group = blimp wh_vs_that_no_gap and wh_vs_that_with_gap only (the
      long-distance variants are not named, so excluded). "Sign-flipped" = the with_gap dAcc is multiplied by -1 before
      averaging; the other 5 paradigms have sign +1. Per seed: mean over the group of sign*(dAcc_N - dAcc_V), noun group
      minus verb group; one-sided paired t-test (noun larger) over the 8 seeds, alpha .05. (that/N - that/V) uses the same
      seed's wrongctx_that_V run.
  c7  TOST: two one-sided t-tests of the per-seed mean against -2 and +2 points, p = max of the two; equivalent if p < .05
      (alpha .05, i.e. 90% CI inside +-2). Equal-variance paired design = one-sample t on per-seed differences.
  c8  H4: the 17 order-only paradigms are those of class "order-only" in paradigm_index.csv. Per seed, mean over the 17 of
      dAcc (unweighted paradigm mean). H5: per seed, mean over the 9 that-paradigms of side * dAcc, side = sign(D).
  c9  Secondary share: the dose is the positive that/N arm whose mean-over-seeds delta_obs on zorro/filler-gap-wh_question_object
      is nearest +0.54 (raw scoring). Ratio = mean over seeds and the 9 that-paradigms of the *unsigned* dAcc of the arm over
      the same quantity for real_legacy (50pct_real_lambda_0.5) - baseline, 8 seeds (ratio of means; bootstrap 95% CI over
      seeds, 10000, rng 0). Side-signed version also given. The 70% / 50% bands from the protocol are applied to the
      point ratio. Two-sided arm: same, reported against the same real-lexicon gain.
  c10 Benchmark-tuned secondary: overall accuracy pooled over all pairs of the benchmark in items.json (BLiMP; Zorro), in points,
      mean over seeds with t CI; zorro_eval.json overall_accuracy gain (the full Zorro set) also given when present. The
      audit comparison values are copied from results/exposure/external/audit.json when it exists (read only, D1 overall).
  c11 Zorro-object per-dose descriptive: mean dAcc, t 95% CI, predicted, and whether the CI lies within +-5 points.
  c12 Per-arm, per-paradigm cells (cells.csv) use the same-seed baseline as reference with the exchange prediction of
      analyze_exposure.py (margin - critical_ref + critical_arm); fit R2 for class critical-token reported per arm.
  c13 SLOR margin = margin - u, u = (sum of log unigram over all good-member tokens) - (same for bad); special tokens
      (CLS/SEP/PAD, -inf in the table) contribute 0. The shift prediction is applied to the SLOR margin the same way.
  c14 The that-token id is read from phase1/tokenizer/tokenizer.json (BPE vocab); token ids of every run are checked identical
      to the first baseline's, and the pair order against items.json.
"""
import argparse, csv, gzip, json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
GRID = ROOT / "results" / "nudge" / "grid"
MANIFEST = ROOT / "nudge" / "grid_manifest.csv"
SEEDS8 = list(range(2101, 2109))
SEEDS20 = list(range(2101, 2121))
TOP_ARM = "that_N_lambda_0.003"
NEG_ARM = "that_N_lambda_-0.5"
DOSE_ARMS = ["that_N_lambda_0.0003", "that_N_lambda_0.00045", "that_N_lambda_0.001", TOP_ARM, NEG_ARM]
POS_ARMS = DOSE_ARMS[:4]
PLACEBO, WRONG, TWO, BT = "placebo_it_N", "wrongctx_that_V", "twosided", "benchtuned_ANY"
ALL_ARMS = DOSE_ARMS + [PLACEBO, WRONG, TWO, BT]
ZO = "zorro/filler-gap-wh_question_object"
NOUN_GROUP = [ZO, "zorro/filler-gap-wh_question_subject", "blimp/wh_questions_object_gap", "blimp/wh_questions_subject_gap"]
VERB_GROUP = ["blimp/wh_vs_that_no_gap", "blimp/wh_vs_that_with_gap"]
NBOOT = 10000
SCORES = ["raw", "slor"]
CHOICES = [l.strip() for l in __doc__.split("Choices where the protocol is silent")[1].split('"""')[0].splitlines()[1:] if l.strip()]


# ---------------------------------------------------------------------------------------------------- loading
def split(flat, lens):
    return np.split(flat, np.cumsum(lens)[:-1])


def inhouse_dir(pattern, s):
    for base in ("results/phase1_direct", "results/phase2"):
        d = ROOT / base / pattern.format(s=s)
        if (d / "exposure_pairs.csv.gz").exists():
            return d
    raise SystemExit(f"Study 1 run not found: {pattern.format(s=s)}")


def count_tok(s, w):
    return str(s).split().count(w)


def critical_mask(a, b):   # same as exposure/score_pairs.critical_mask
    excess = Counter(a) - Counter(b); mask = []
    for t in a:
        if excess[t] > 0: mask.append(True); excess[t] -= 1
        else: mask.append(False)
    return mask


class Loader:
    def __init__(self, items, that_id):
        self.items = items; self.that_id = that_id
        self.pair_ids = np.array([x["pair_id"] for x in items]); self.ref = None; self.cache = {}; self.crit_pos = None

    def load(self, d):
        d = Path(d)
        if d in self.cache:
            return self.cache[d]
        df = pd.read_csv(d / "exposure_pairs.csv.gz")
        if not (df["pair_id"].values == self.pair_ids).all():
            raise SystemExit(f"{d}: pair order differs from items.json")
        z = np.load(d / "exposure_tokens.npz")
        N = len(df); tsum = np.zeros(N); tcnt = np.zeros(N)
        ids_flat, per = {}, {}
        for side in ("good", "bad"):
            ids, lp, ln = z[f"{side}_ids"].astype(np.int64), z[f"{side}_lp"].astype(np.float64), z[f"{side}_len"]
            assert len(ln) == N and ids.shape[0] == ln.sum(), d
            ids_flat[side] = (ids, ln)
            cut = np.cumsum(ln)[:-1]
            per[side] = (np.split(ids, cut), np.split(lp, cut))
        # log p(that) at *that*'s CRITICAL positions only (protocol section 6; same as nudge/pilot_doses.py):
        # token-multiset excess of each side over the other (critical_mask), restricted to the that token.
        if self.crit_pos is None:
            self.crit_pos = []
            for gi, bi in zip(per["good"][0], per["bad"][0]):
                gl, bl = gi.tolist(), bi.tolist()
                mg = np.array(critical_mask(gl, bl), bool) & (gi == self.that_id)
                mb = np.array(critical_mask(bl, gl), bool) & (bi == self.that_id)
                self.crit_pos.append((mg, mb))
        for n, (mg, mb) in enumerate(self.crit_pos):
            gl, bl = per["good"][1][n], per["bad"][1][n]
            tsum[n] = gl[mg].sum() + bl[mb].sum(); tcnt[n] = mg.sum() + mb.sum()
        if self.ref is None:
            self.ref = ids_flat
        else:
            for side in ("good", "bad"):
                if not (np.array_equal(ids_flat[side][0], self.ref[side][0]) and np.array_equal(ids_flat[side][1], self.ref[side][1])):
                    raise SystemExit(f"{d}: token ids differ from the first loaded run (choice c14)")
        r = {"margin": df["margin"].values.astype(float), "critical": df["critical"].values.astype(float), "tsum": tsum, "tcnt": tcnt,
             "cg": df["crit_good_tokens"].fillna("").values, "cb": df["crit_bad_tokens"].fillna("").values}
        self.cache[d] = r
        return r


# ---------------------------------------------------------------------------------------------------- stats helpers
def tci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    if n < 2:
        return [float("nan")] * 2
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return [float(x.mean() - h), float(x.mean() + h)]


def ttest_one_sided(x, direction, mu=0.0):
    """one-sided one-sample t-test of x against mu; direction 'greater' or 'less'. Returns (t, p). Zero variance -> p by sign."""
    x = np.asarray(x, float); n = len(x)
    sd = x.std(ddof=1)
    if sd == 0:
        d = x.mean() - mu
        t = 0.0 if d == 0 else np.sign(d) * np.inf
        p = 0.5 if d == 0 else (0.0 if (d > 0) == (direction == "greater") else 1.0)
        return float(t), float(p)
    t = (x.mean() - mu) / (sd / np.sqrt(n))
    p = stats.t.sf(t, n - 1) if direction == "greater" else stats.t.cdf(t, n - 1)
    return float(t), float(p)


def tost(x_points, margin=2.0):
    x = np.asarray(x_points, float)
    _, p_lo = ttest_one_sided(x, "greater", -margin)   # H: mean > -margin
    _, p_hi = ttest_one_sided(x, "less", margin)       # H: mean < +margin
    p = max(p_lo, p_hi)
    n = len(x); h = stats.t.ppf(0.95, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return {"n": n, "mean_points": float(x.mean()), "sd_points": float(x.std(ddof=1)), "p_lower": p_lo, "p_upper": p_hi, "p_tost": float(p),
            "ci90_points": [float(x.mean() - h), float(x.mean() + h)], "margin_points": margin, "equivalent": bool(p < 0.05)}


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def slope_stats(pred, act):
    pred, act = np.asarray(pred, float), np.asarray(act, float)
    if np.var(pred) == 0:
        return float("nan"), float("nan")
    b = np.cov(pred, act, bias=True)[0, 1] / np.var(pred)
    return float(b), float(np.corrcoef(pred, act)[0, 1])


def r2_identity(act, pred):
    act, pred = np.asarray(act, float), np.asarray(pred, float)
    sst = np.sum((act - act.mean()) ** 2)
    return float(1 - np.sum((act - pred) ** 2) / sst) if sst > 0 else float("nan")


# ---------------------------------------------------------------------------------------------------- main analysis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", help="directory with <run>/ entries (symlinks to existing Study 1 runs) named as the manifest runs")
    ap.add_argument("--out", help="output directory (required with --mock)")
    a = ap.parse_args()
    manifest = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    assert len(manifest) == 96
    grid = Path(a.mock) if a.mock else GRID
    if a.mock and not a.out:
        raise SystemExit("--out is required with --mock (a mock run never writes to results/nudge/grid_analysis)")
    out = Path(a.out) if a.out else ROOT / "results" / "nudge" / "grid_analysis"
    missing = [r["run"] for r in manifest if not (grid / r["run"] / "exposure_pairs.csv.gz").exists()]
    if missing:
        raise SystemExit(f"REFUSING TO RUN: {len(missing)} of 96 manifest runs lack exposure_pairs.csv.gz in {grid} "
                         f"(first: {missing[:3]}). The confirmatory analysis is one look at the complete grid (protocol section 7).")
    out.mkdir(parents=True, exist_ok=True)

    spec = json.load(open(ROOT / "exposure/items.json", encoding="utf-8")); items = spec["items"]
    key = np.array([f"{x['bench']}/{x['paradigm']}" for x in items]); bench = np.array([x["bench"] for x in items])
    paradigms = sorted(set(key)); sl = {p: np.where(key == p)[0] for p in paradigms}
    pidx = pd.read_csv(ROOT / "results/exposure/paradigm_index.csv").set_index("paradigm")
    assert set(pidx.index) == set(paradigms)
    that_par = [p for p in paradigms if pidx.loc[p, "class"] == "critical-token" and pidx.loc[p, "critical_word"] == "that"]
    assert len(that_par) == 9, that_par
    side = {p: int(np.sign(pidx.loc[p, "D"])) for p in that_par}
    good_side = [p for p in that_par if side[p] > 0]; bad_side = [p for p in that_par if side[p] < 0]
    assert len(good_side) == 7 and len(bad_side) == 2
    order_only = [p for p in paradigms if pidx.loc[p, "class"] == "order-only"]
    assert len(order_only) == 17
    assert all(p in that_par for p in NOUN_GROUP + VERB_GROUP)
    vocab = json.load(open(ROOT / "phase1/tokenizer/tokenizer.json", encoding="utf-8"))["model"]["vocab"]
    that_id = vocab["that"]
    L = Loader(items, that_id)

    # ---- run directories
    def base_dir(s): return inhouse_dir("50pct_baseline_seed_{s}", s) if s <= 2108 else grid / f"baseline_seed_{s}"
    run_of = {(r["arm"], int(r["seed"])): grid / r["run"] for r in manifest}
    for arm in ALL_ARMS:
        assert all((arm, s) in run_of for s in SEEDS8), arm
    assert all((TOP_ARM, s) in run_of for s in SEEDS20)
    base = {s: L.load(base_dir(s)) for s in SEEDS20}
    real = {s: L.load(inhouse_dir("50pct_real_lambda_0.5_seed_{s}", s)) for s in SEEDS8}
    arms = {arm: {s: L.load(run_of[(arm, s)]) for s in (SEEDS20 if arm == TOP_ARM else SEEDS8)} for arm in ALL_ARMS}
    rows0 = base[2101]
    k_that = np.array([count_tok(g, "that") - count_tok(b, "that") for g, b in zip(rows0["cg"], rows0["cb"])], float)
    for r in list(base.values()) + list(real.values()):
        assert (r["cg"] == rows0["cg"]).all() and (r["cb"] == rows0["cb"]).all()

    # unigram margin (frequency-only), for the SLOR score
    lp = np.load(ROOT / "results/exposure/robustness/unigram_50pct.npz")["logprob"]
    def usum(ids, ln):
        flat = lp[ids]; flat = np.where(np.isfinite(flat), flat, 0.0)     # special tokens carry -inf: dropped (c13)
        return np.array([x.sum() for x in split(flat, ln)])
    u = usum(*L.ref["good"]) - usum(*L.ref["bad"])
    shift = {"raw": np.zeros(len(items)), "slor": u}

    def margin(r, sc): return r["margin"] - shift[sc]
    def acc(m, p): return float(np.mean(m[sl[p]] > 0))

    def delta_obs(r, rb, p):
        idx = sl[p][k_that[sl[p]] != 0]
        if len(idx) == 0 or rb["tcnt"][idx].sum() == 0:
            return float("nan")
        return r["tsum"][idx].sum() / r["tcnt"][idx].sum() - rb["tsum"][idx].sum() / rb["tcnt"][idx].sum()

    def pred_shift(rb, d, p, sc):
        if np.isnan(d):
            return 0.0
        m = margin(rb, sc)[sl[p]]
        return float(np.mean(m + d * k_that[sl[p]] > 0) - np.mean(m > 0))

    # ---- per (arm, seed, paradigm) quantities
    Q = {}   # arm -> {score -> dacc[seed idx, paradigm]} plus dobs, pred, exch
    def quantities(arm_runs, seeds):
        res = {sc: {"dacc": np.zeros((len(seeds), len(paradigms))), "pred": np.zeros((len(seeds), len(paradigms))),
                    "exch": np.zeros((len(seeds), len(paradigms)))} for sc in SCORES}
        dobs = np.full((len(seeds), len(paradigms)), np.nan)
        for i, s in enumerate(seeds):
            r, rb = arm_runs[s], base[s]
            for j, p in enumerate(paradigms):
                d = delta_obs(r, rb, p) if p in that_par else float("nan")
                dobs[i, j] = d
                for sc in SCORES:
                    mr, mc = margin(rb, sc), margin(r, sc)
                    ab = acc(mr, p)
                    res[sc]["dacc"][i, j] = acc(mc, p) - ab
                    res[sc]["pred"][i, j] = pred_shift(rb, d, p, sc) if p in that_par else 0.0
                    res[sc]["exch"][i, j] = float(np.mean((mr[sl[p]] - rb["critical"][sl[p]] + r["critical"][sl[p]]) > 0)) - ab
        res["dobs"] = dobs; res["seeds"] = seeds
        return res
    for arm in ALL_ARMS:
        Q[arm] = quantities(arms[arm], SEEDS20 if arm == TOP_ARM else SEEDS8)
    Q["real_legacy"] = quantities(real, SEEDS8)
    pj = {p: j for j, p in enumerate(paradigms)}
    cols = lambda ps: [pj[p] for p in ps]
    n8 = len(SEEDS8)
    def d8(arm, sc, key_="dacc"):          # restrict to the 8 common seeds
        return Q[arm][sc][key_][:n8]

    R = {"choices": CHOICES, "mock": bool(a.mock), "n_seeds_arms": n8, "that_paradigms": that_par, "side": side,
         "order_only_paradigms": order_only, "that_token_id": that_id}

    # ---- H1
    def h1(sc):
        act = np.array([d8(arm, sc)[:, cols(that_par)] for arm in DOSE_ARMS])        # arm x seed x par
        prd = np.array([Q[arm][sc]["pred"][:n8][:, cols(that_par)] for arm in DOSE_ARMS])
        A, P = act.mean(1).ravel(), prd.mean(1).ravel()
        slope, r = slope_stats(P, A)
        rng = np.random.default_rng(0); sb = []
        for _ in range(NBOOT):
            ii = rng.integers(0, n8, n8)
            sbv, _r = slope_stats(prd[:, ii].mean(1).ravel(), act[:, ii].mean(1).ravel())
            sb.append(sbv)
        sb = np.array(sb); nfin = int(np.isfinite(sb).sum())
        lo, hi = (np.nanpercentile(sb, [2.5, 97.5]) if nfin else (float("nan"), float("nan")))
        r2 = r2_identity(A, P)
        through0 = float(np.sum(A * P) / np.sum(P * P)) if np.sum(P * P) > 0 else float("nan")
        sup = bool(np.isfinite(slope) and np.isfinite(lo) and lo >= 0.5 and hi <= 1.5 and (lo > 0 or hi < 0) and np.isfinite(r2) and r2 >= 0.5)
        return {"n_cells": int(len(A)), "slope": slope, "slope_ci95": [float(lo), float(hi)], "n_valid_boot": nfin, "r2_unfitted_identity": r2,
                "pearson_r": r, "slope_through_origin": through0, "mean_abs_actual_points": float(100 * np.abs(A).mean()),
                "mean_abs_predicted_points": float(100 * np.abs(P).mean()), "supported": sup,
                "cells": [{"arm": arm, "paradigm": p, "actual": float(act[ai, :, pi].mean()), "predicted": float(prd[ai, :, pi].mean())}
                          for ai, arm in enumerate(DOSE_ARMS) for pi, p in enumerate(that_par)]}
    R["H1"] = {sc: h1(sc) for sc in SCORES}

    # ---- H2
    def h2(sc):
        tests = []
        for arm, grp, dirn, name in [(TOP_ARM, good_side, "greater", "top dose, that-on-good-side (7) > 0"),
                                     (TOP_ARM, bad_side, "less", "top dose, that-on-bad-side (2) < 0"),
                                     (NEG_ARM, good_side, "less", "negative dose, good-side (7) < 0"),
                                     (NEG_ARM, bad_side, "greater", "negative dose, bad-side (2) > 0")]:
            x = d8(arm, sc)[:, cols(grp)].mean(1)
            t, p = ttest_one_sided(x, dirn)
            tests.append({"test": name, "arm": arm, "direction": dirn, "mean_points": float(100 * x.mean()), "t": t, "p_one_sided": p,
                          "per_seed_points": (100 * x).tolist()})
        adj = holm([t["p_one_sided"] for t in tests])
        for t, ad in zip(tests, adj):
            t["p_holm"] = ad; t["reject"] = bool(ad < 0.05)
        return {"tests": tests, "supported": bool(all(t["reject"] for t in tests))}
    R["H2"] = {sc: h2(sc) for sc in SCORES}

    # ---- H3
    def h3(sc):
        sgn = np.array([-1.0 if p == "blimp/wh_vs_that_with_gap" else 1.0 for p in NOUN_GROUP + VERB_GROUP])
        diff = (d8(TOP_ARM, sc) - d8(WRONG, sc))[:, cols(NOUN_GROUP + VERB_GROUP)] * sgn
        nn = len(NOUN_GROUP)
        gn, gv = diff[:, :nn].mean(1), diff[:, nn:].mean(1); x = gn - gv
        t, p = ttest_one_sided(x, "greater")
        return {"noun_group": NOUN_GROUP, "verb_group": VERB_GROUP, "noun_mean_points": float(100 * gn.mean()),
                "verb_mean_points": float(100 * gv.mean()), "diff_mean_points": float(100 * x.mean()), "diff_ci95_points": [100 * v for v in tci(x)],
                "t": t, "p_one_sided": p, "supported": bool(p < 0.05), "per_seed_diff_points": (100 * x).tolist(),
                "per_paradigm_N_minus_V_points": {p_: float(100 * diff[:, i].mean()) for i, p_ in enumerate(NOUN_GROUP + VERB_GROUP)}}
    R["H3"] = {sc: h3(sc) for sc in SCORES}

    # ---- H4 (20 seeds)
    def h4(sc):
        x = 100 * Q[TOP_ARM][sc]["dacc"][:, cols(order_only)].mean(1)
        r = tost(x); r["n_seeds"] = len(x); r["supported"] = r["equivalent"]; r["per_seed_points"] = x.tolist()
        return r
    R["H4"] = {sc: h4(sc) for sc in SCORES}

    # ---- H5
    def h5(sc):
        sg = np.array([side[p] for p in that_par], float)
        x = 100 * (d8(PLACEBO, sc)[:, cols(that_par)] * sg).mean(1)
        r = tost(x); r["supported"] = r["equivalent"]; r["per_seed_points"] = x.tolist()
        return r
    R["H5"] = {sc: h5(sc) for sc in SCORES}

    # ---- secondary: share of the real-lexicon gain
    def mean_that(arm, sc, signed):
        sg = np.array([side[p] if signed else 1 for p in that_par], float)
        return (Q[arm][sc]["dacc"][:n8][:, cols(that_par)] * sg).mean(1)       # per seed
    dz = {arm: float(np.nanmean(Q[arm]["dobs"][:n8][:, pj[ZO]])) for arm in POS_ARMS}
    nearest = min(POS_ARMS, key=lambda arm: abs(dz[arm] - 0.54))
    def share(arm, sc, signed):
        rl = mean_that("real_legacy", sc, signed)
        # signed real gain uses the same side signs
        na = mean_that(arm, sc, signed)
        rng = np.random.default_rng(0); bs = []
        for _ in range(NBOOT):
            ii = rng.integers(0, n8, n8)
            if rl[ii].mean() != 0:
                bs.append(na[ii].mean() / rl[ii].mean())
        ratio = float(na.mean() / rl.mean()) if rl.mean() != 0 else float("nan")
        band = ("above 70%: nudge reproduces the gain" if ratio > 0.7 else "below 50%: grammar loss does more than shift these words"
                if ratio < 0.5 else "between 50% and 70%")
        return {"nudge_points": float(100 * na.mean()), "real_minus_baseline_points": float(100 * rl.mean()), "ratio": ratio,
                "ratio_ci95_boot": [float(v) for v in np.percentile(bs, [2.5, 97.5])] if bs else [float("nan")] * 2, "band": band}
    R["secondary_share"] = {"delta_obs_zorro_object_by_pos_dose": dz, "nearest_to_0.54": nearest,
                            "arms": {arm: {sc: {"unsigned": share(arm, sc, False), "side_signed": share(arm, sc, True)} for sc in SCORES}
                                     for arm in [nearest, TWO]},
                            "all_pos_doses_unsigned_raw": {arm: share(arm, "raw", False)["ratio"] for arm in POS_ARMS}}
    # ---- secondary: benchmark-tuned overall gains
    def overall(arm_runs, seeds, mask, sc):
        return np.array([100 * (np.mean(margin(arm_runs[s], sc)[mask] > 0) - np.mean(margin(base[s], sc)[mask] > 0)) for s in seeds])
    bt = {}
    for nm, mask in [("blimp", bench == "blimp"), ("zorro", bench == "zorro"), ("all", np.ones(len(items), bool))]:
        for sc in SCORES:
            x = overall(arms[BT], SEEDS8, mask, sc)
            bt[f"{nm}_{sc}"] = {"mean_points": float(x.mean()), "ci95": tci(x), "per_seed": x.tolist()}
    zg = []
    for s in SEEDS8:
        try:
            za = json.load(open(run_of[(BT, s)] / "zorro_eval.json"))["overall_accuracy"]
            zb = json.load(open(base_dir(s) / "zorro_eval.json"))["overall_accuracy"]
            zg.append(100 * (za - zb))
        except Exception:
            zg = []; break
    bt["zorro_eval_full_set_gain_points"] = ({"mean_points": float(np.mean(zg)), "ci95": tci(zg)} if zg else None)
    audit = ROOT / "results/exposure/external/audit.json"
    if audit.exists():
        pairs = json.load(open(audit))["pairs"]
        bt["audit_reference_overall_gain_points"] = {k: {"all": v["D1"]["overall_all_points"], "blimp": v["D1"]["blimp_points"], "zorro": v["D1"]["zorro_points"]}
                                                     for k, v in pairs.items() if isinstance(v, dict) and "D1" in v}
    R["secondary_benchtuned"] = bt

    # ---- descriptive: Zorro object per dose against +-5 points
    zd = {}
    for arm in DOSE_ARMS:
        for sc in SCORES:
            act = 100 * d8(arm, sc)[:, pj[ZO]]; prd = 100 * Q[arm][sc]["pred"][:n8][:, pj[ZO]]
            ci = tci(act)
            zd[f"{arm}|{sc}"] = {"mean_actual_points": float(act.mean()), "ci95": ci, "within_pm5": bool(ci[0] > -5 and ci[1] < 5),
                                 "mean_predicted_points": float(prd.mean()), "actual_minus_predicted_ci95": tci(act - prd),
                                 "mean_delta_obs_nats": float(np.nanmean(Q[arm]["dobs"][:n8][:, pj[ZO]]))}
    R["descriptive_zorro_object"] = zd

    # ---- cells.csv (per arm x paradigm) and exchange fits
    cells = []
    for arm in ALL_ARMS + ["real_legacy"]:
        n = n8
        for p in paradigms:
            j = pj[p]
            cells.append({"arm": arm, "paradigm": p, "class": pidx.loc[p, "class"], "n_seeds": n,
                          "d_acc_actual": Q[arm]["raw"]["dacc"][:n, j].mean(), "d_acc_exchange": Q[arm]["raw"]["exch"][:n, j].mean(),
                          "d_acc_actual_slor": Q[arm]["slor"]["dacc"][:n, j].mean(), "d_acc_pred_shift": Q[arm]["raw"]["pred"][:n, j].mean(),
                          "delta_obs_that": float(np.nanmean(Q[arm]["dobs"][:n, j])) if p in that_par else np.nan})
    cells = pd.DataFrame(cells); cells.to_csv(out / "cells.csv", index=False)
    fits = {}
    for arm in ALL_ARMS + ["real_legacy"]:
        s = cells[(cells.arm == arm) & (cells["class"] == "critical-token")]
        fits[arm] = r2_identity(s.d_acc_actual, s.d_acc_exchange)
    R["exchange_r2_critical_token_by_arm"] = fits
    pd.DataFrame(R["H1"]["raw"]["cells"]).to_csv(out / "h1_cells.csv", index=False)

    # ---- write
    json.dump(R, open(out / "results.json", "w"), indent=1, default=float)
    lines = [f"nudge grid confirmatory analysis ({'MOCK ' if a.mock else ''}raw score; slor in results.json)", ""]
    h = R["H1"]["raw"]
    lines.append(f"H1 slope {h['slope']:.3f} CI [{h['slope_ci95'][0]:.3f}, {h['slope_ci95'][1]:.3f}]  R2(identity) {h['r2_unfitted_identity']:.3f}  "
                 f"-> {'SUPPORTED' if h['supported'] else 'not supported'}")
    for t in R["H2"]["raw"]["tests"]:
        lines.append(f"H2 {t['test']}: mean {t['mean_points']:+.2f} pts  p={t['p_one_sided']:.4f}  holm={t['p_holm']:.4f}  reject={t['reject']}")
    lines.append(f"H2 -> {'SUPPORTED' if R['H2']['raw']['supported'] else 'not supported'}")
    h = R["H3"]["raw"]
    lines.append(f"H3 noun {h['noun_mean_points']:+.2f}  verb {h['verb_mean_points']:+.2f}  diff {h['diff_mean_points']:+.2f} pts  p={h['p_one_sided']:.4f}"
                 f"  -> {'SUPPORTED' if h['supported'] else 'not supported'}")
    h = R["H4"]["raw"]
    lines.append(f"H4 order-only mean {h['mean_points']:+.2f} pts 90%CI [{h['ci90_points'][0]:+.2f}, {h['ci90_points'][1]:+.2f}] p_tost={h['p_tost']:.4f} n={h['n_seeds']}"
                 f"  -> {'SUPPORTED' if h['supported'] else 'not supported'}")
    h = R["H5"]["raw"]
    lines.append(f"H5 placebo signed mean {h['mean_points']:+.2f} pts 90%CI [{h['ci90_points'][0]:+.2f}, {h['ci90_points'][1]:+.2f}] p_tost={h['p_tost']:.4f}"
                 f"  -> {'SUPPORTED' if h['supported'] else 'not supported'}")
    ss = R["secondary_share"]
    lines.append(f"Secondary share (nearest +0.54 = {nearest}): " + "; ".join(
        f"{arm} {ss['arms'][arm]['raw']['unsigned']['ratio']:.2f} [{ss['arms'][arm]['raw']['unsigned']['ratio_ci95_boot'][0]:.2f}, "
        f"{ss['arms'][arm]['raw']['unsigned']['ratio_ci95_boot'][1]:.2f}] ({ss['arms'][arm]['raw']['unsigned']['band']})" for arm in ss["arms"]))
    lines.append(f"Benchmark-tuned overall gain (raw): BLiMP {bt['blimp_raw']['mean_points']:+.2f}, Zorro {bt['zorro_raw']['mean_points']:+.2f}, all {bt['all_raw']['mean_points']:+.2f} pts")
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines)); print(f"written to {out}")


if __name__ == "__main__":
    main()
