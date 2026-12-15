r"""Step 1c of phase 4: does order-only paradigm accuracy register change over training?
Decision rule in exposure/PLAN_step1c.md. Reads results/exposure/checkpoint_scores/*.csv.gz,
writes results/exposure/checkpoint_scores_summary.json and checkpoint_trajectory.csv.

Usage:  python exposure/analyze_checkpoints.py
"""
import csv, gzip, json, re
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SC = ROOT / "results" / "exposure" / "checkpoint_scores"
PAT = re.compile(r"^50pct_baseline_seed_(\d+)__step(\d+)\.csv\.gz$")
STEPS = [1000, 2000, 5000, 10000, 20000, 30000, 40000, 50000]


def read(f):
    per = defaultdict(list)
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            per[f"{r['bench']}/{r['paradigm']}"].append(float(r["margin"]))
    return {k: np.array(v) for k, v in per.items()}


def ci(d):
    d = np.asarray(d, float); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(.975, n - 1) * se
    return {"mean": float(m), "ci95": [float(m - h), float(m + h)], "excludes_0": bool(m - h > 0 or m + h < 0)}


def main():
    idx = {r["paradigm"]: r for r in csv.DictReader(open(ROOT / "results" / "exposure" / "paradigm_index.csv"))}
    data = defaultdict(dict)
    for f in SC.glob("*.csv.gz"):
        m = PAT.match(f.name)
        if m:
            data[int(m.group(1))][int(m.group(2))] = read(f)
    seeds = sorted(data)
    if len(seeds) != 8 or any(sorted(data[s]) != STEPS for s in seeds):
        raise SystemExit(f"incomplete grid: { {s: sorted(data[s]) for s in seeds} }")
    # Validation: checkpoint-50000 equals final_model, so margins must match exposure_pairs.csv.gz
    for s in seeds:
        ref = read(ROOT / "results" / "phase1_direct" / f"50pct_baseline_seed_{s}" / "exposure_pairs.csv.gz")
        worst = max(np.max(np.abs(ref[k] - data[s][50000][k])) for k in ref)
        if worst > 1e-4:
            raise SystemExit(f"seed {s}: step-50000 margins differ from exposure_pairs.csv.gz by {worst}")

    acc = lambda s, st, k: float(np.mean(data[s][st][k] > 0))
    paradigms = sorted(idx)
    traj = []
    for k in paradigms:
        for st in STEPS:
            traj.append({"paradigm": k, "class": idx[k]["class"], "step": st,
                         "acc_mean": float(np.mean([acc(s, st, k) for s in seeds]))})
    with open(ROOT / "results" / "exposure" / "checkpoint_trajectory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(traj[0])); w.writeheader(); w.writerows(traj)

    out = {"validation": "step-50000 margins equal exposure_pairs.csv.gz for all 8 seeds", "order_only": {}, "by_class": {}}
    oo = [k for k in paradigms if idx[k]["class"] == "order-only"]
    for lo in (10000, 1000):
        res = {k: ci([acc(s, 50000, k) - acc(s, lo, k) for s in seeds]) for k in oo}
        out["order_only"][f"50k-{lo // 1000}k"] = {
            "per_paradigm": res,
            "mean_abs_change": float(np.mean([abs(v["mean"]) for v in res.values()])),
            "n_ci_excludes_0": int(sum(v["excludes_0"] for v in res.values())), "n_paradigms": len(oo)}
    for cls in ["critical-token", "other-lexical", "symmetric/other", "order-only"]:
        ks = [k for k in paradigms if idx[k]["class"] == cls]
        out["by_class"][cls] = {st: float(np.mean([np.mean([acc(s, st, k) for s in seeds]) for k in ks])) for st in STEPS}
    p = out["order_only"]["50k-10k"]
    a_ok, b_ok = p["mean_abs_change"] >= 0.05, p["n_ci_excludes_0"] >= 9
    out["verdict"] = ("usable no-change control: (a) and (b) hold" if a_ok and b_ok else
                      "(a) holds, (b) fails: usable only for the paradigms that change" if a_ok else
                      "(a) fails: order-only accuracy does not register change in trained models")
    json.dump(out, open(ROOT / "results" / "exposure" / "checkpoint_scores_summary.json", "w"), indent=2)
    for c, v in out["by_class"].items():
        print(f"{c:18s} " + " ".join(f"{v[st]:.3f}" for st in STEPS))
    for k, v in p["per_paradigm"].items():
        print(f"  {k:60s} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    print(f"50k-10k: mean |change| {p['mean_abs_change']:.3f}, {p['n_ci_excludes_0']}/{p['n_paradigms']} CIs exclude 0")
    q = out["order_only"]["50k-1k"]
    print(f"50k-1k:  mean |change| {q['mean_abs_change']:.3f}, {q['n_ci_excludes_0']}/{q['n_paradigms']} CIs exclude 0")
    print("VERDICT", out["verdict"])


if __name__ == "__main__":
    main()
