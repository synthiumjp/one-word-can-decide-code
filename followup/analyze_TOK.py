r"""Confirmatory analysis for followup/PLAN_TOK_FROZEN.md: Study 2's word nudge replicated under a second tokenizer
(WordPiece, followup/tokenizer_TOK). Run once, after all 24 runs are trained and scored.

Runs: results/followup/TOK/{baseline,that_N_lambda_0.003,that_N_lambda_-0.5}_seed_{2101..2108}.
Every quantity is computed with the helpers of nudge/analyze_grid.py (imported, unchanged): the Loader (critical
positions of *that* = token-multiset excess restricted to the that token), delta_obs, the shift prediction from the
same-seed baseline's own margins, slope/R^2, one-sided t, TOST and Holm. Raw (summed log-probability) scores only;
the SLOR variant of Study 2 needs a unigram table in the BPE vocabulary and is not part of this plan.

HW1 (primary)  calibration: 2 doses x 9 that-paradigms = 18 cells (8-seed means); slope of actual on predicted;
               supported if the 95% seed-bootstrap CI (10,000, rng 0, as Study 2) lies within [0.5, 1.5] and excludes 0
               and the unfitted R^2 against the identity line is >= 0.5.
HW2            signed specificity: 4 one-sided paired t-tests over seeds, Holm (as Study 2's H2).
HW3            order-only: at +0.003, mean change over the 17 order-only paradigms within +-2 points (paired TOST).
Under-dosing   a dose whose mean delta_obs on Zorro object items is below 0.5 nats in absolute value is reported as
               under-dosed; its HW2 tests are reported but the readings are not applied to it.
Descriptive    per-dose Zorro object change (actual, predicted); delta_obs per that-paradigm; overall Zorro and BLiMP;
               baseline accuracies; the same quantities for the BPE runs of Study 2 at the same seeds and doses,
               recomputed with the same code (labelled as a comparison, not a test).
Output: results/followup/TOK_analysis/{analysis_TOK.json, report.txt}
Usage: py -3.12 followup/analyze_TOK.py [--mock DIR --out DIR]
"""
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("analyze_grid", ROOT / "nudge" / "analyze_grid.py")
ag = importlib.util.module_from_spec(spec); spec.loader.exec_module(ag)

SEEDS = list(range(2101, 2109))
BASE, POS, NEG = "baseline", "that_N_lambda_0.003", "that_N_lambda_-0.5"
DOSES = [POS, NEG]
ZO = ag.ZO
NBOOT = 10000
UNDER = 0.5


def tok_vocab(path):
    return json.load(open(path, encoding="utf-8"))["model"]["vocab"]


def analyse(run_dir, vocab, items, key, paradigms, sl, pidx, check_tok=None):
    """run_dir(arm, seed) -> Path. Returns per-arm quantities and descriptive accuracies."""
    L = ag.Loader(items, vocab["that"])
    if check_tok is not None:
        for arm in [BASE] + DOSES:
            for s in SEEDS:
                tj = run_dir(arm, s) / "final_model" / "tokenizer.json"
                if tok_vocab(tj) != check_tok:
                    raise SystemExit(f"{tj}: vocabulary differs from followup/tokenizer_TOK")
    base = {s: L.load(run_dir(BASE, s)) for s in SEEDS}
    runs = {arm: {s: L.load(run_dir(arm, s)) for s in SEEDS} for arm in DOSES}
    r0 = base[SEEDS[0]]
    k_that = np.array([ag.count_tok(g, "that") - ag.count_tok(b, "that") for g, b in zip(r0["cg"], r0["cb"])], float)
    that_par = [p for p in paradigms if pidx.loc[p, "class"] == "critical-token" and pidx.loc[p, "critical_word"] == "that"]

    def acc(m, p): return float(np.mean(m[sl[p]] > 0))

    def delta_obs(r, rb, p):
        idx = sl[p][k_that[sl[p]] != 0]
        if len(idx) == 0 or rb["tcnt"][idx].sum() == 0:
            return float("nan")
        return r["tsum"][idx].sum() / r["tcnt"][idx].sum() - rb["tsum"][idx].sum() / rb["tcnt"][idx].sum()

    def pred_shift(rb, d, p):
        if np.isnan(d):
            return 0.0
        m = rb["margin"][sl[p]]
        return float(np.mean(m + d * k_that[sl[p]] > 0) - np.mean(m > 0))

    Q = {}
    for arm in DOSES:
        dacc = np.zeros((len(SEEDS), len(paradigms))); pred = np.zeros_like(dacc); dobs = np.full_like(dacc, np.nan)
        for i, s in enumerate(SEEDS):
            r, rb = runs[arm][s], base[s]
            for j, p in enumerate(paradigms):
                dacc[i, j] = acc(r["margin"], p) - acc(rb["margin"], p)
                if p in that_par:
                    dobs[i, j] = delta_obs(r, rb, p); pred[i, j] = pred_shift(rb, dobs[i, j], p)
        Q[arm] = {"dacc": dacc, "pred": pred, "dobs": dobs}
    bench = np.array([x["bench"] for x in items])
    overall = {}
    for arm in [BASE] + DOSES:
        rr = base if arm == BASE else runs[arm]
        overall[arm] = {nm: [100 * float(np.mean(rr[s]["margin"][m] > 0)) for s in SEEDS]
                        for nm, m in (("zorro", bench == "zorro"), ("blimp", bench == "blimp"), ("zorro_object", key == ZO))}
    return Q, overall, that_par, k_that


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", help="directory with <arm>_seed_<s>/ entries standing in for the 24 runs (code test only)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.mock and not a.out:
        raise SystemExit("--out is required with --mock")
    grid = Path(a.mock) if a.mock else ROOT / "results/followup/TOK"
    out = Path(a.out) if a.out else ROOT / "results/followup/TOK_analysis"
    names = [f"{arm}_seed_{s}" for arm in [BASE] + DOSES for s in SEEDS]
    missing = [n for n in names if not ((grid / n / "exposure_pairs.csv.gz").exists() and (grid / n / "exposure_tokens.npz").exists())]
    if missing:
        raise SystemExit(f"REFUSING TO RUN: {len(missing)} of 24 runs not scored (first {missing[:3]}); one look at the complete set.")

    items = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
    key = np.array([f"{x['bench']}/{x['paradigm']}" for x in items])
    paradigms = sorted(set(key)); sl = {p: np.where(key == p)[0] for p in paradigms}
    pidx = pd.read_csv(ROOT / "results/exposure/paradigm_index.csv").set_index("paradigm")
    order_only = [p for p in paradigms if pidx.loc[p, "class"] == "order-only"]
    assert len(order_only) == 17
    pj = {p: j for j, p in enumerate(paradigms)}; cols = lambda ps: [pj[p] for p in ps]

    tok = tok_vocab(ROOT / "followup/tokenizer_TOK/tokenizer.json")
    Q, overall, that_par, _ = analyse(lambda arm, s: grid / f"{arm}_seed_{s}", tok, items, key, paradigms, sl, pidx, check_tok=tok)
    assert len(that_par) == 9
    side = {p: int(np.sign(pidx.loc[p, "D"])) for p in that_par}
    good = [p for p in that_par if side[p] > 0]; bad = [p for p in that_par if side[p] < 0]
    assert len(good) == 7 and len(bad) == 2
    n = len(SEEDS)
    R = {"seeds": SEEDS, "arms": DOSES, "that_token_id": tok["that"], "that_paradigms": that_par, "order_only": order_only}

    dz = {arm: float(np.nanmean(Q[arm]["dobs"][:, pj[ZO]])) for arm in DOSES}
    under = {arm: bool(abs(dz[arm]) < UNDER) for arm in DOSES}
    R["dosing"] = {"delta_obs_zorro_object_nats": dz, "under_dosed": under,
                   "delta_obs_by_that_paradigm": {arm: {p: float(np.nanmean(Q[arm]["dobs"][:, pj[p]])) for p in that_par} for arm in DOSES}}

    # HW1
    act = np.array([Q[arm]["dacc"][:, cols(that_par)] for arm in DOSES]); prd = np.array([Q[arm]["pred"][:, cols(that_par)] for arm in DOSES])
    A, P = act.mean(1).ravel(), prd.mean(1).ravel()
    slope, r = ag.slope_stats(P, A)
    rng = np.random.default_rng(0); sb = []
    for _ in range(NBOOT):
        ii = rng.integers(0, n, n)
        sb.append(ag.slope_stats(prd[:, ii].mean(1).ravel(), act[:, ii].mean(1).ravel())[0])
    sb = np.array(sb); nfin = int(np.isfinite(sb).sum())
    lo, hi = np.nanpercentile(sb, [2.5, 97.5]) if nfin else (float("nan"), float("nan"))
    r2 = ag.r2_identity(A, P)
    R["HW1"] = {"n_cells": int(len(A)), "slope": slope, "slope_ci95": [float(lo), float(hi)], "n_valid_boot": nfin,
                "r2_unfitted_identity": r2, "pearson_r": r,
                "supported": bool(np.isfinite(slope) and np.isfinite(lo) and lo >= 0.5 and hi <= 1.5 and (lo > 0 or hi < 0)
                                  and np.isfinite(r2) and r2 >= 0.5),
                "cells": [{"arm": arm, "paradigm": p, "actual_points": 100 * float(act[ai, :, pi].mean()),
                           "predicted_points": 100 * float(prd[ai, :, pi].mean())}
                          for ai, arm in enumerate(DOSES) for pi, p in enumerate(that_par)]}

    # HW2
    tests = []
    for arm, grp, dirn, name in [(POS, good, "greater", "+0.003, that on good side (7) > 0"), (POS, bad, "less", "+0.003, that on bad side (2) < 0"),
                                 (NEG, good, "less", "-0.5, good side (7) < 0"), (NEG, bad, "greater", "-0.5, bad side (2) > 0")]:
        x = Q[arm]["dacc"][:, cols(grp)].mean(1); t, p = ag.ttest_one_sided(x, dirn)
        tests.append({"test": name, "arm": arm, "mean_points": 100 * float(x.mean()), "ci95_points": [100 * v for v in ag.tci(x)],
                      "t": t, "p_one_sided": p, "under_dosed": under[arm], "per_seed_points": (100 * x).tolist()})
    for t, ad in zip(tests, ag.holm([t["p_one_sided"] for t in tests])):
        t["p_holm"] = ad; t["reject"] = bool(ad < 0.05)
    R["HW2"] = {"tests": tests, "supported": bool(all(t["reject"] for t in tests if not t["under_dosed"]) and not all(under.values()))}

    # HW3
    x = 100 * Q[POS]["dacc"][:, cols(order_only)].mean(1)
    h = ag.tost(x); h["supported"] = h["equivalent"]; h["per_seed_points"] = x.tolist(); R["HW3"] = h

    # descriptive
    def zo(arm):
        a_, p_ = 100 * Q[arm]["dacc"][:, pj[ZO]], 100 * Q[arm]["pred"][:, pj[ZO]]
        return {"actual_points": float(a_.mean()), "actual_ci95": ag.tci(a_), "predicted_points": float(p_.mean())}
    R["descriptive"] = {"zorro_object_by_dose": {arm: zo(arm) for arm in DOSES},
                        "accuracy_by_arm_mean": {arm: {k: float(np.mean(v)) for k, v in o.items()} for arm, o in overall.items()}}

    # descriptive comparison: Study 2's BPE runs at the same seeds and doses, same code
    if True:   # also in --mock: Study 2's BPE runs are already analysed, so this exercises the code without a new look
        bpe = tok_vocab(ROOT / "phase1/tokenizer/tokenizer.json")
        def bpe_dir(arm, s):
            return ag.inhouse_dir("50pct_baseline_seed_{s}", s) if arm == BASE else ROOT / f"results/nudge/grid/{arm}_seed_{s}"
        Qb, ob, tpb, _ = analyse(bpe_dir, bpe, items, key, paradigms, sl, pidx)
        actb = np.array([Qb[arm]["dacc"][:, cols(that_par)] for arm in DOSES]).mean(1).ravel()
        prdb = np.array([Qb[arm]["pred"][:, cols(that_par)] for arm in DOSES]).mean(1).ravel()
        sbp, _ = ag.slope_stats(prdb, actb)
        R["bpe_comparison"] = {
            "note": "Study 2 BPE runs, seeds 2101-2108, same two doses, recomputed with this script's code; descriptive only",
            "delta_obs_zorro_object_nats": {arm: float(np.nanmean(Qb[arm]["dobs"][:, pj[ZO]])) for arm in DOSES},
            "slope_18_cells": sbp, "r2_unfitted_identity": ag.r2_identity(actb, prdb),
            "signed_means_points": {f"{arm} {g}": 100 * float(Qb[arm]["dacc"][:, cols(grp)].mean())
                                    for arm in DOSES for g, grp in (("good", good), ("bad", bad))},
            "order_only_pos_points": 100 * float(Qb[POS]["dacc"][:, cols(order_only)].mean()),
            "zorro_object_by_dose": {arm: {"actual_points": 100 * float(Qb[arm]["dacc"][:, pj[ZO]].mean()),
                                           "predicted_points": 100 * float(Qb[arm]["pred"][:, pj[ZO]].mean())} for arm in DOSES},
            "accuracy_by_arm_mean": {arm: {k: float(np.mean(v)) for k, v in o.items()} for arm, o in ob.items()},
            "baseline_minus_bpe_baseline_points": {k: float(np.mean(np.array(overall[BASE][k]) - np.array(ob[BASE][k])))
                                                   for k in overall[BASE]}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis_TOK.json").write_text(json.dumps(R, indent=1))
    lines = [f"dosing {R['dosing']['delta_obs_zorro_object_nats']} under-dosed {under}",
             f"HW1 slope {slope:.3f} CI [{lo:.3f}, {hi:.3f}] R2 {r2:.3f} supported {R['HW1']['supported']}",
             *[f"HW2 {t['test']}: {t['mean_points']:+.2f} pts, p_holm {t['p_holm']:.2g}" for t in tests],
             f"HW2 supported {R['HW2']['supported']}",
             f"HW3 order-only {h['mean_points']:+.2f} pts, 90% CI {h['ci90_points']}, p_tost {h['p_tost']:.2g}, supported {h['supported']}",
             f"descriptive {json.dumps(R['descriptive'])}"]
    if "bpe_comparison" in R:
        lines.append(f"bpe_comparison {json.dumps(R['bpe_comparison'])}")
    (out / "report.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
