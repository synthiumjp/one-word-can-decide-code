r"""Critical-token exposure analysis (exploratory, phase 4). Needs exposure_pairs.csv.gz in
each scored run directory (exposure/score_pairs.py) and exposure/items.json.

Outputs (results/exposure/):
  paradigm_index.csv  text-level class and critical word of every paradigm, with the
                      model-based exposure index S = D * f(0) from the baseline models
  cells.csv           one row per (condition, paradigm): actual accuracy change against the
                      paired reference, the change predicted by exchanging only the critical
                      tokens' scores, and the first-order prediction f(0) * delta(critical)
  analysis.json       summary statistics, including how well the predictions track the
                      actual changes, overall and by paradigm class

Definitions
  D(p, w)   share of pairs of paradigm p with word w only in the grammatical member minus
            share with w only in the ungrammatical member (word-level, whitespace tokens)
  class     order-only: >= 99% of pairs have identical word multisets;
            critical-token: some word has |D| >= 0.5;
            other-lexical: otherwise, if a bag-of-words classifier separates the members
            (>= 95%, 5-fold CV); symmetric/other: the rest
  f_p(0)    density at zero of the baseline models' pair margins (Gaussian KDE, pooled seeds)
  exchange  per pair: margin_ref - critical_ref + critical_cond; accuracy of that
            hypothetical margin minus the reference accuracy

Usage:  python exposure/analyze_exposure.py
"""
import csv, gzip, json, re, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "exposure"

COND_PATTERNS = [
    (r"^50pct_baseline_seed_(\d+)$", "baseline", "study1"),
    (r"^50pct_real_lambda_0\.5_seed_(\d+)$", "real_legacy", "study1"),
    (r"^50pct_random_lex(\d+)_lambda_0\.5_seed_(\d+)$", "shuffled_{0}_legacy", "study1"),
    (r"^50pct_roleperm_lex(\d+)_lambda_0\.5_seed_(\d+)$", "roleperm_{0}_legacy", "study1"),
    (r"^50pct_category_only_lambda_0\.5_seed_(\d+)$", "category_only", "study1"),
    (r"^50pct_real_fixed_seed_(\d+)$", "real_corrected", "study2a"),
    (r"^50pct_random_fixed_lex(\d+)_seed_(\d+)$", "shuffled_{0}_corrected", "study2a"),
    (r"^50pct_R_real_correct_seed_(\d+)$", "R", "study2b"),
    (r"^50pct_T_that_comp_correct_seed_(\d+)$", "T_that_relabelled", "study2b"),
    (r"^50pct_W_what_pro_correct_seed_(\d+)$", "W_what_relabelled", "study2b"),
    (r"^50pct_P_it_comp_correct_seed_(\d+)$", "P_placebo", "study2b"),
]
# (condition, reference) pairs to compare, paired by seed
CONTRASTS = ([(c, "baseline") for c in ["real_legacy", "shuffled_99_legacy", "shuffled_2026_legacy", "shuffled_31415_legacy",
                                       "roleperm_4101_legacy", "roleperm_4102_legacy", "roleperm_4103_legacy", "category_only",
                                       "real_corrected", "shuffled_99_corrected", "shuffled_2026_corrected", "shuffled_31415_corrected"]]
             + [(c, "R") for c in ["T_that_relabelled", "W_what_relabelled", "P_placebo"]])


def classify(name):
    for pat, cond, study in COND_PATTERNS:
        m = re.match(pat, name)
        if m:
            g = m.groups()
            return (cond.format(*g[:-1]) if len(g) > 1 else cond), int(g[-1])
    return None, None


def load_runs():
    runs = defaultdict(dict)   # cond -> seed -> dict(paradigm -> arrays)
    for base in ["results/phase1_direct", "results/phase2"]:
        for d in sorted((ROOT / base).glob("50pct_*")):
            f = d / "exposure_pairs.csv.gz"
            if not f.exists():
                continue
            cond, seed = classify(d.name)
            if cond is None:
                continue
            per = defaultdict(lambda: {"margin": [], "critical": []})
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    k = f"{r['bench']}/{r['paradigm']}"
                    per[k]["margin"].append(float(r["margin"])); per[k]["critical"].append(float(r["critical"]))
            runs[cond][seed] = {k: {a: np.array(v[a]) for a in v} for k, v in per.items()}
    return runs


def text_index(items):
    by = defaultdict(list)
    for x in items:
        by[f"{x['bench']}/{x['paradigm']}"].append(x)
    rows = {}
    for k, xs in by.items():
        n = len(xs); D = Counter(); order_only = 0; X = []
        for x in xs:
            g, b = Counter(x["good"].lower().split()), Counter(x["bad"].lower().split())
            dg, db = g - b, b - g
            if not dg and not db:
                order_only += 1
            for w in dg: D[w] += 1
            for w in db: D[w] -= 1
            X.append({w: g[w] - b[w] for w in set(g) | set(b) if g[w] != b[w]})
        top = max(D.items(), key=lambda kv: abs(kv[1])) if D else ("", 0)
        bow = bow_accuracy(X)
        Dtop = top[1] / n
        cls = ("order-only" if order_only / n >= 0.99 else "critical-token" if abs(Dtop) >= 0.5
               else "other-lexical" if bow >= 0.95 else "symmetric/other")
        rows[k] = {"paradigm": k, "n": n, "order_only_share": order_only / n, "critical_word": top[0],
                   "D": Dtop, "bow_accuracy": bow, "class": cls}
    return rows


def bow_accuracy(X, seed=0):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    if all(not x for x in X):
        return 0.5
    rng = random.Random(seed); Xs, y = [], []
    for x in X:
        if rng.random() < 0.5: Xs.append(x); y.append(1)
        else: Xs.append({k: -v for k, v in x.items()}); y.append(0)
    M = DictVectorizer().fit_transform(Xs); y = np.array(y); acc = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(M, y):
        acc.append(LogisticRegression(max_iter=2000, C=10).fit(M[tr], y[tr]).score(M[te], y[te]))
    return float(np.mean(acc))


def density_at_zero(m):
    m = np.asarray(m)
    if m.std() == 0:
        return float("nan")
    return float(stats.gaussian_kde(m)(0.0)[0])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.load(open(Path(__file__).with_name("items.json"), encoding="utf-8"))
    idx = text_index(spec["items"])
    runs = load_runs()
    print("conditions found:", {c: len(s) for c, s in runs.items()})
    base = runs.get("baseline", {})
    paradigms = sorted(idx)
    for k in paradigms:
        if base:
            m = np.concatenate([base[s][k]["margin"] for s in base])
            idx[k]["f0_baseline"] = density_at_zero(m)
            idx[k]["S"] = idx[k]["D"] * idx[k]["f0_baseline"]
            idx[k]["baseline_acc"] = float(np.mean([np.mean(base[s][k]["margin"] > 0) for s in base]))
            idx[k]["baseline_critical_share"] = float(np.mean(np.concatenate([base[s][k]["critical"] for s in base])) /
                                                      np.mean(m)) if np.mean(m) != 0 else float("nan")
    with open(OUT / "paradigm_index.csv", "w", newline="") as f:
        cols = ["paradigm", "class", "critical_word", "D", "order_only_share", "bow_accuracy", "f0_baseline", "S",
                "baseline_acc", "baseline_critical_share", "n"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for k in paradigms: w.writerow(idx[k])

    cells = []
    for cond, ref in CONTRASTS:
        if cond not in runs or ref not in runs:
            continue
        seeds = sorted(set(runs[cond]) & set(runs[ref]))
        for k in paradigms:
            act, exch, lin = [], [], []
            for s in seeds:
                c, r = runs[cond][s][k], runs[ref][s][k]
                acc_r = np.mean(r["margin"] > 0)
                act.append(np.mean(c["margin"] > 0) - acc_r)
                exch.append(np.mean((r["margin"] - r["critical"] + c["critical"]) > 0) - acc_r)
                lin.append(density_at_zero(r["margin"]) * (c["critical"].mean() - r["critical"].mean())
                           if r["margin"].std() > 0 else np.nan)
            cells.append({"condition": cond, "reference": ref, "paradigm": k, "class": idx[k]["class"],
                          "n_seeds": len(seeds), "d_acc_actual": float(np.mean(act)),
                          "d_acc_exchange": float(np.mean(exch)), "d_acc_linear": float(np.nanmean(lin)),
                          "d_acc_actual_sd": float(np.std(act, ddof=1)) if len(act) > 1 else float("nan")})
    with open(OUT / "cells.csv", "w", newline="") as f:
        if cells:
            w = csv.DictWriter(f, fieldnames=list(cells[0])); w.writeheader(); w.writerows(cells)

    def fit(sub, pred):
        a = np.array([c["d_acc_actual"] for c in sub]); p = np.array([c[pred] for c in sub])
        ok = ~np.isnan(p); a, p = a[ok], p[ok]
        if len(a) < 3:
            return None
        r = float(np.corrcoef(a, p)[0, 1])
        r2 = float(1 - np.sum((a - p) ** 2) / np.sum((a - a.mean()) ** 2))   # no fitting: prediction used as-is
        share = float(np.sum(a * p) / np.sum(a * a))
        return {"n_cells": int(len(a)), "r": r, "r2_unfitted": r2, "projection_share": share,
                "mean_abs_actual": float(np.mean(np.abs(a)))}
    summary = {"n_items": spec["n_items"], "items_sha256": spec["items_sha256"],
               "conditions": {c: sorted(s) for c, s in runs.items()},
               "class_counts": Counter(v["class"] for v in idx.values()), "fits": {}}
    for bench in ["zorro", "blimp", "all"]:
        for cls in ["all", "critical-token", "other-lexical", "symmetric/other", "order-only"]:
            sub = [c for c in cells if (bench == "all" or c["paradigm"].startswith(bench)) and (cls == "all" or c["class"] == cls)]
            for pred in ["d_acc_exchange", "d_acc_linear"]:
                res = fit(sub, pred)
                if res:
                    summary["fits"][f"{bench}|{cls}|{pred}"] = res
    json.dump(summary, open(OUT / "analysis.json", "w"), indent=2, default=str)
    print(json.dumps(summary["class_counts"], indent=1))
    for k, v in summary["fits"].items():
        print(f"{k:55s} n={v['n_cells']:4d} r={v['r']:+.2f} R2={v['r2_unfitted']:+.2f} share={v['projection_share']:.2f} mean|act|={v['mean_abs_actual']:.3f}")


if __name__ == "__main__":
    main()
