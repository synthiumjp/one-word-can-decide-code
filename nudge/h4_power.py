r"""H4 power check by simulation (nudge/PREREGISTRATION.md section 6, H4).

H4: at the top dose, with 20 seeds against 20 baselines, the mean dAcc over the 17 order-only paradigms lies within +-2 points
(paired TOST, alpha .05). The protocol asks for the power of this test to be checked by simulation on the baseline runs before
the nudge runs are analysed, and reported whatever it shows.

Method. For each baseline run, a = mean over the 17 order-only paradigms (class "order-only" in paradigm_index.csv) of the
paradigm accuracy (mean margin > 0), in points. SD of a over the baselines is sigma_run. A nudge run and its baseline are two
independent training runs, so the per-seed paired difference has SD sqrt(2) * sigma_run (conservative: no credit for any
correlation induced by the shared seed). Simulate n_seeds = 20 per-seed differences ~ Normal(theta, 2 sigma_run^2) and apply the
same paired TOST as nudge/analyze_grid.py (one-sample t on the differences against -2 and +2, p = max, equivalent if p < .05).
Power(theta) is reported for true effects theta in {0, .5, 1, 1.5, 2} points, at the point estimate of sigma_run and at its
upper 90% confidence limit (chi-square), so the small number of baselines is visible. Also reported: the largest |theta| with
power >= 0.8, and the per-baseline values.

Usage (Windows python 3.12):  py -3.12 nudge/h4_power.py [--baselines DIRS...] [--n-seeds 20] [--out FILE.json]
Default baselines: the 8 existing Study 1 baselines (seeds 2101-2108). It must never be pointed at nudge-grid runs other than the
grid's own baseline runs. It will be rerun on the 20 baselines (2101-2108 existing + 2109-2120 from the grid) once the grid is
complete, before any nudge run is analysed:  --baselines <the 20 dirs>.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
MARGIN = 2.0


def tost_p(x, margin=MARGIN):
    n = len(x); m = x.mean(axis=-1); se = x.std(axis=-1, ddof=1) / np.sqrt(n)
    p_lo = stats.t.sf((m + margin) / se, n - 1); p_hi = stats.t.cdf((m - margin) / se, n - 1)
    return np.maximum(p_lo, p_hi)


def power(theta, sigma_diff, n, nsim=20000, rng=None):
    x = rng.normal(theta, sigma_diff, size=(nsim, n))
    return float((tost_p(x) < 0.05).mean())


def default_baselines():
    out = []
    for s in range(2101, 2109):
        for base in ("results/phase1_direct", "results/phase2"):
            d = ROOT / base / f"50pct_baseline_seed_{s}"
            if (d / "exposure_pairs.csv.gz").exists():
                out.append(d); break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", nargs="*")
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--out")
    a = ap.parse_args()
    dirs = [Path(d) for d in a.baselines] if a.baselines else default_baselines()
    pidx = pd.read_csv(ROOT / "results/exposure/paradigm_index.csv").set_index("paradigm")
    oo = set(pidx.index[pidx["class"] == "order-only"]); assert len(oo) == 17
    vals = []
    for d in dirs:
        df = pd.read_csv(d / "exposure_pairs.csv.gz")
        df["p"] = df["bench"] + "/" + df["paradigm"]
        df = df[df["p"].isin(oo)]
        vals.append(100 * df.groupby("p")["margin"].apply(lambda m: (m > 0).mean()).mean())
    vals = np.array(vals); n = len(vals)
    sig = float(vals.std(ddof=1)); sig_hi = float(sig * np.sqrt((n - 1) / stats.chi2.ppf(0.10, n - 1)))
    rng = np.random.default_rng(0)
    res = {"n_baselines": n, "baselines": [d.name for d in dirs], "order_only_mean_acc_points": vals.tolist(), "sigma_run_points": sig,
           "sigma_run_upper90_points": sig_hi, "sigma_diff_points": float(np.sqrt(2) * sig), "n_seeds_simulated": a.n_seeds, "margin_points": MARGIN,
           "power": {}}
    for label, sg in [("point", sig), ("upper90", sig_hi)]:
        res["power"][label] = {str(t): power(t, np.sqrt(2) * sg, a.n_seeds, rng=rng) for t in [0, 0.5, 1, 1.5, 2]}
        grid = np.arange(0, 2.001, 0.05)
        ok = [t for t in grid if power(t, np.sqrt(2) * sg, a.n_seeds, nsim=4000, rng=rng) >= 0.8]
        res["power"][label]["largest_abs_theta_with_power_ge_0.8"] = float(max(ok)) if ok else None
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
