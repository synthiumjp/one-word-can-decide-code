"""
Phase 1 confirmatory analysis (pre-registered; see phase1/PREREGISTRATION.md).

Unit of analysis is the training seed. For each seed the random-grammar
score is the mean over the lexicon permutations run with that seed, so the
nesting of runs inside permutations does not inflate n.

Usage
-----
New Phase 1 runs (each run dir holds run_meta.json + zorro_eval.json):
    py -3.12 phase1/analyze_phase1.py --results-dir results/phase1_direct
Stage 2 arms, if present in the same folder, are analysed automatically.

Check against the original, exploratory data (reproduces the CDL paper cell):
    py -3.12 phase1/analyze_phase1.py --legacy --data-frac 50 --lambda 0.5
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent

PRIMARY = "filler"
COSTS = {"sv": "agreement_subject_verb", "dn": "agreement_determiner_noun"}
SESOI_PP = 4.5          # smallest effect of interest, used for power planning only
ORIGINAL_H1_PP = 8.84   # exploratory estimate at 50% data, lambda 0.5
EQUIV_MARGIN_PP = 3.0   # equivalence margin for H2b (percentage points)
ALPHA = 0.05
MIN_SEEDS = 6           # a contrast is tested only with at least this many paired seeds
SECOND_CELL = 25        # data fraction of the stage 2 generality cell (H6)
N_BOOT = 10000
BOOT_SEED = 20261115


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def _phenomena(zorro_json: Path) -> dict:
    d = json.loads(zorro_json.read_text(encoding="utf-8"))
    out = {k: 100.0 * v["accuracy"] for k, v in d["phenomenon_results"].items()}
    out["overall"] = 100.0 * d["overall_accuracy"]
    return out


def load_phase1(results_dir: Path) -> pd.DataFrame:
    rows = []
    for meta_path in sorted(results_dir.glob("*/run_meta.json")):
        run_dir = meta_path.parent
        zorro = run_dir / "zorro_eval.json"
        if not zorro.exists():
            print(f"  [incomplete, skipped] {run_dir.name}", file=sys.stderr)
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        rows.append({**meta, "run_name": run_dir.name, **_phenomena(zorro)})
    if not rows:
        sys.exit(f"No completed runs with run_meta.json under {results_dir}")
    df = pd.DataFrame(rows)
    df["lambda"] = df["lambda"].astype(float)
    df["seed"] = df["seed"].astype(int)
    return df


def load_legacy(data_frac: int, lam: float) -> pd.DataFrame:
    """Original study: all_results.csv plus reduced-data baselines on disk."""
    df = pd.read_csv(ROOT / "all_results.csv")
    df["lambda"] = df["lambda"].fillna(0.0)
    seed = df["run_name"].str.extract(r"seed_?(\d+)$")[0].astype(int)
    lex = df["run_name"].str.extract(r"lexseed(\d+)")[0]
    df = df.assign(seed=seed, lexicon_id=lex.fillna("real"))
    df = df[(df["data_frac"] == data_frac)]
    df = df[(df["condition"] == "baseline") | np.isclose(df["lambda"], lam)]

    # Reduced-data baselines were never aggregated into all_results.csv.
    if not (df["condition"] == "baseline").any():
        rows = []
        pat = re.compile(rf"^{data_frac}pct_baseline_seed_(\d+)$")
        for run_dir in sorted((ROOT / "results" / "sample_efficiency").iterdir()):
            m = pat.match(run_dir.name)
            zorro = run_dir / "zorro_eval.json"
            if m and zorro.exists():
                rows.append({"run_name": run_dir.name, "condition": "baseline",
                             "data_frac": data_frac, "lambda": 0.0,
                             "seed": int(m.group(1)), "lexicon_id": "none",
                             **_phenomena(zorro)})
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    return df


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def per_seed(df: pd.DataFrame, condition: str, col: str) -> pd.Series:
    """Seed-level score; averages over lexicon permutations where present."""
    return df[df["condition"] == condition].groupby("seed")[col].mean()


def paired(a: pd.Series, b: pd.Series):
    seeds = sorted(set(a.index) & set(b.index))
    if len(seeds) < 3:
        sys.exit(f"Need >=3 seeds present in both arms; found {len(seeds)}")
    return a.loc[seeds].to_numpy(), b.loc[seeds].to_numpy(), seeds


def boot_ci(diff: np.ndarray, level: float = 0.95):
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def directional(a, b, alternative: str) -> dict:
    """Paired comparison a vs b. alternative is for (a - b)."""
    diff = a - b
    t = stats.ttest_rel(a, b, alternative=alternative)
    try:
        w = stats.wilcoxon(diff, alternative=alternative, method="exact").pvalue
    except ValueError:
        w = float("nan")
    lo, hi = boot_ci(diff)
    sd = diff.std(ddof=1)
    return {"n_seeds": len(diff), "mean_diff_pp": diff.mean(),
            "ci95_lo": lo, "ci95_hi": hi,
            "d_z": diff.mean() / sd if sd > 0 else float("nan"),
            "t": t.statistic, "p_t": t.pvalue, "p_wilcoxon": w}


def tost(a, b, margin: float) -> dict:
    diff = a - b
    n = len(diff)
    se = diff.std(ddof=1) / np.sqrt(n)
    p_lower = stats.t.sf((diff.mean() + margin) / se, n - 1)   # H0: diff <= -margin
    p_upper = stats.t.cdf((diff.mean() - margin) / se, n - 1)  # H0: diff >= +margin
    lo, hi = boot_ci(diff, level=0.90)
    return {"n_seeds": n, "mean_diff_pp": diff.mean(), "ci90_lo": lo,
            "ci90_hi": hi, "margin_pp": margin, "p_tost": max(p_lower, p_upper)}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def run_level_d(df, col) -> float:
    """Pooled-SD Cohen's d on runs, for comparison with the CDL paper only."""
    r = df[df["condition"] == "real_grammar"][col].to_numpy()
    x = df[df["condition"] == "random_grammar"][col].to_numpy()
    sp = np.sqrt(((len(r) - 1) * r.var(ddof=1) + (len(x) - 1) * x.var(ddof=1))
                 / (len(r) + len(x) - 2))
    return (r.mean() - x.mean()) / sp


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--data-frac", type=int, default=50)
    ap.add_argument("--lambda", dest="lam", type=float, default=0.5)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.legacy:
        df = load_legacy(args.data_frac, args.lam)
        df_all = df
        label = f"LEGACY (exploratory) data, {args.data_frac}% data, lambda={args.lam}"
    else:
        if not args.results_dir:
            sys.exit("Give --results-dir, or --legacy")
        df_all = load_phase1(Path(args.results_dir))
        df_all = df_all[(df_all["condition"] == "baseline") | np.isclose(df_all["lambda"], args.lam)]
        df = df_all[df_all["data_frac"].astype(int) == args.data_frac]
        if df.empty:
            sys.exit(f"No runs at {args.data_frac}% data under {args.results_dir}")
        label = f"Phase 1 confirmatory data from {args.results_dir}, {args.data_frac}% data cell"

    print("=" * 74)
    print(label)
    print("=" * 74)
    counts = df.groupby(["condition", "lexicon_id"]).size()
    print("\nRuns per arm:\n" + counts.to_string())

    pheno = [c for c in df.columns if c in {
        "overall", "agreement_determiner_noun", "agreement_subject_verb",
        "anaphor_agreement", "argument_structure", "binding", "case",
        "ellipsis", "filler", "irregular", "island", "local_attractor",
        "npi_licensing", "quantifiers"}]
    print("\nMean accuracy (%) by condition:")
    print(df.groupby("condition")[pheno].mean().round(1).T.to_string())

    real_f, rand_f = per_seed(df, "real_grammar", PRIMARY), per_seed(df, "random_grammar", PRIMARY)
    results = {}

    # ---- H1 (primary, alpha = .05, uncorrected) ----
    a, b, seeds = paired(real_f, rand_f)
    h1 = directional(a, b, "greater")
    h1["run_level_cohens_d"] = run_level_d(df, PRIMARY)
    h1["enough_seeds"] = bool(h1["n_seeds"] >= MIN_SEEDS) or args.legacy
    h1["supported"] = bool(h1["p_t"] < ALPHA and h1["enough_seeds"])
    h1["ci_excludes_original_estimate"] = bool(h1["ci95_hi"] < ORIGINAL_H1_PP)
    results["H1_filler_real_gt_random"] = h1
    print(f"\nH1  filler: real > random   seeds={seeds}")
    print(f"    diff = {h1['mean_diff_pp']:+.2f} pp  95% CI [{h1['ci95_lo']:+.2f}, {h1['ci95_hi']:+.2f}]"
          f"  d_z = {h1['d_z']:.2f}  run-level d = {h1['run_level_cohens_d']:.2f}")
    print(f"    paired t = {h1['t']:.2f}, p = {h1['p_t']:.4g};  Wilcoxon exact p = {h1['p_wilcoxon']:.4g}")
    if not h1["enough_seeds"]:
        print(f"    Only {h1['n_seeds']} paired seeds (< {MIN_SEEDS}): H1 cannot be tested yet.")
    else:
        print(f"    Decision rule (one-sided p < {ALPHA}): "
              f"{'SUPPORTED' if h1['supported'] else 'NOT SUPPORTED -> STOP RULE APPLIES'}")
    if h1["supported"] and h1["ci_excludes_original_estimate"]:
        print(f"    Note: 95% CI lies below the original {ORIGINAL_H1_PP} pp -> report as attenuated.")

    # ---- Secondary family (Holm) ----
    secondary, names = {}, {}
    has_base = (df["condition"] == "baseline").any()
    if not has_base:
        print("\n[No baseline runs found: H2a and H3 not tested]")
    for tag, col in COSTS.items():
        real_c, rand_c = per_seed(df, "real_grammar", col), per_seed(df, "random_grammar", col)
        if has_base:
            a, b, _ = paired(real_c, per_seed(df, "baseline", col))
            key = f"H2a_{tag}"
            names[key] = f"H2a_{col}_real_lt_baseline"
            results[names[key]] = directional(a, b, "less")
            secondary[key] = results[names[key]]["p_t"]
        a, b, _ = paired(real_c, rand_c)
        key = f"H2b_{tag}"
        names[key] = f"H2b_{col}_real_equiv_random"
        results[names[key]] = tost(a, b, EQUIV_MARGIN_PP)
        secondary[key] = results[names[key]]["p_tost"]
    if has_base:
        a, b, _ = paired(real_f, per_seed(df, "baseline", PRIMARY))
        names["H3"] = "H3_filler_real_gt_baseline"
        results[names["H3"]] = directional(a, b, "greater")
        secondary["H3"] = results[names["H3"]]["p_t"]

    adj = holm(secondary)
    print("\nSecondary hypotheses (Holm-corrected across those tested):")
    for k in sorted(secondary):
        r = results[names[k]]
        r["p_holm"] = adj[k]
        ci = (f"95% CI [{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}]" if "ci95_lo" in r
              else f"90% CI [{r['ci90_lo']:+.2f}, {r['ci90_hi']:+.2f}] vs +/-{r['margin_pp']} pp")
        print(f"  {names[k]:<48} diff = {r['mean_diff_pp']:+.2f} pp  {ci}"
              f"  p = {secondary[k]:.4g}  p_holm = {adj[k]:.4g}  n = {r['n_seeds']}")

    # ---- Stage 2 (run only if H1 was supported; Holm across H4 and H5) ----
    stage2 = {"H4": ("category_only", "H4_filler_real_gt_category_only"),
              "H5": ("role_permuted_grammar", "H5_filler_real_gt_role_permuted")}
    present = {k: v for k, v in stage2.items() if (df["condition"] == v[0]).any()}
    cell2 = df_all[df_all["data_frac"].astype(int) == SECOND_CELL]
    has_h6 = (not args.legacy and args.data_frac != SECOND_CELL
              and (cell2["condition"] == "real_grammar").any()
              and (cell2["condition"] == "random_grammar").any())
    if present or has_h6:
        pvals = {}
        if has_h6:
            a, b, _ = paired(per_seed(cell2, "real_grammar", PRIMARY),
                             per_seed(cell2, "random_grammar", PRIMARY))
            r = directional(a, b, "greater")
            r["equivalence"] = tost(a, b, EQUIV_MARGIN_PP)
            name6 = f"H6_filler_real_gt_random_at_{SECOND_CELL}pct"
            results[name6] = r
            pvals["H6"] = r["p_t"]
            present = dict(present, H6=("real_grammar", name6))
        for k, (cond, name) in present.items():
            if k == "H6":
                continue
            a, b, _ = paired(real_f, per_seed(df, cond, PRIMARY))
            r = directional(a, b, "greater")
            r["equivalence"] = tost(a, b, EQUIV_MARGIN_PP)
            results[name] = r
            pvals[k] = r["p_t"]
        adj2 = holm(pvals)
        print("\nStage 2 (Holm across those tested)")
        for k in sorted(present):
            name = present[k][1]
            r = results[name]
            r["p_holm"] = adj2[k]
            r["supported"] = bool(adj2[k] < ALPHA)
            eq = r["equivalence"]
            print(f"  {name:<36} diff = {r['mean_diff_pp']:+.2f} pp  "
                  f"95% CI [{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}]  p = {pvals[k]:.4g}  "
                  f"p_holm = {adj2[k]:.4g}  n = {r['n_seeds']}")
            print(f"  {'':<36} equivalence within +/-{eq['margin_pp']} pp: p = {eq['p_tost']:.4g}")
        if "H4" in present:
            r = results[present["H4"][1]]
            if r["supported"]:
                verdict = "the grammar adds to category supervision"
            elif r["equivalence"]["p_tost"] < ALPHA:
                verdict = "category supervision alone accounts for the gain"
            else:
                verdict = "inconclusive: neither a difference nor equivalence was shown"
            print(f"  Reading of H4: {verdict}.")

    if args.out:
        focal = [PRIMARY] + list(COSTS.values()) + ["overall"]
        per = (df_all.assign(data_frac=df_all["data_frac"].astype(int))
               .groupby(["data_frac", "condition", "seed"])[focal].mean().round(2)
               .reset_index().sort_values(["data_frac", "condition", "seed"]))
        per_path = str(args.out).replace(".json", "") + ".per_seed.csv"
        per.to_csv(per_path, index=False)
        runs_path = str(args.out).replace(".json", "") + ".per_run.csv"
        df_all.sort_values(["data_frac", "condition", "lexicon_id", "seed"]).to_csv(runs_path, index=False)
        print(f"\nWrote {per_path}\nWrote {runs_path}")
        Path(args.out).write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
