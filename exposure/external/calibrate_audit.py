r"""POST HOC calibration of the audit classification (AUDIT_DEVIATIONS.md D6). Not part of the frozen AUDIT_PLAN.md.

Written 8 Dec 2026, after the audit, the nudge grid and an independent review had been seen. The review showed that the
section-5 label "structural" fires for comparisons with no structural prior. This script measures how often each label
and each criterion fire under three kinds of null comparison, all run through the unchanged analyze_audit.analyze_pair:

  N1 checkpoint pairs: in-house baseline, later vs earlier training step, same seeds (results/exposure/checkpoint_scores),
     8 seeds pooled and each seed alone (n=1).
  N2 seed vs seed, in-house: all ordered pairs of the 20 baselines (2101-2108 Study 1, 2109-2120 nudge grid), n=1; and
     disjoint 2-seed vs 2-seed groupings (n=2, Y2's seed count).
  N3 seed vs seed, external (causal, Yang tokenizer and unigram table): all ordered pairs within each Yang family
     (linear_only {96,128}; linear_only_chunk, linear_dyck_chunk {0,96,128}; TPT_10Mf {96,128}), n=1.

For M1 and Y2 (the two primary pairs labelled "structural"), each statistic (overall gain, D4, rest-scored gain) is placed
in the null distribution of the matching seed count: empirical upper-tail share of null pairs at least as large.
Checkpoint score files carry margins only, so their token ids are taken from the first baseline (same tokenizer, same
items; checked by analyze_audit for real runs).

Usage (Windows python 3.12):  py -3.12 exposure/external/calibrate_audit.py  -> results/exposure/external/calibration/
"""
import itertools, json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "exposure/external"))
import analyze_audit as AA

OUT = ROOT / "results/exposure/external/calibration"
CK = ROOT / "results/exposure/checkpoint_scores"
GRID = ROOT / "results/nudge/grid"
S8, S20 = list(range(2101, 2109)), list(range(2101, 2121))
STATS = {"gain": lambda r: r["D1"]["overall_all_points"], "D4": lambda r: r["D4"]["mean_points"],
         "rest": lambda r: r["D5"]["rest_gain_points"], "R2crit": lambda r: r["D2"]["r2_critical_forward"]}


def bdir(s):
    if s <= 2108:
        for b in ("results/phase1_direct", "results/phase2"):
            d = ROOT / b / f"50pct_baseline_seed_{s}"
            if (d / "exposure_pairs.csv.gz").exists(): return str(d)
    return str(GRID / f"baseline_seed_{s}")


def summarise(rs):
    cl = Counter(r["class"] for r in rs)
    out = {"n_comparisons": len(rs), "classes": dict(cl),
           "structural_criterion_rate": float(np.mean([r["structural_criterion"] for r in rs])),
           "gain_ge_1_rate": float(np.mean([STATS["gain"](r) >= 1 for r in rs]))}
    for k, f in STATS.items():
        v = np.array([f(r) for r in rs], float)
        out[k] = {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)) if len(v) > 1 else None,
                  "q95": float(np.nanquantile(v, .95)), "max": float(np.nanmax(v)), "values": v.tolist()}
    return out


def tail(null, x):   # share of null comparisons with a statistic at least as large as x
    v = np.array(null["values"], float); v = v[~np.isnan(v)]
    return float(np.mean(v >= x))


def main():
    items = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
    pidx = pd.read_csv(ROOT / "results/exposure/paradigm_index.csv").set_index("paradigm")
    inh_lp = np.load(AA.INH_UNI)["logprob"]
    real_load = AA.load_run
    base0 = real_load(bdir(2101), items)

    def load_ck(d, items_):      # checkpoint csv.gz: margins only; token ids from the first baseline
        d = Path(d)
        if d.suffix == ".gz":
            t = pd.read_csv(d)
            assert (t["pair_id"].values == np.array([x["pair_id"] for x in items_])).all()
            return {"margin": t["margin"].values.astype(float), "critical": t["critical"].values.astype(float),
                    "good_ids": base0["good_ids"], "bad_ids": base0["bad_ids"], "name": d.name}
        return real_load(d, items_)

    def run(P, B, lp, loader=real_load):
        AA.load_run = loader
        try: return AA.analyze_pair("null", {"P": P, "B": B}, items, pidx, lp)[0]
        finally: AA.load_run = real_load

    res = {"note": __doc__.split("Usage")[0].strip(), "null": {}, "primary": {}}

    # N1 checkpoints
    ck = {}
    for a, b in ((50000, 10000), (50000, 20000), (50000, 30000), (20000, 10000), (10000, 5000), (5000, 1000)):
        P = [str(CK / f"50pct_baseline_seed_{s}__step{a}.csv.gz") for s in S8]
        Bq = [str(CK / f"50pct_baseline_seed_{s}__step{b}.csv.gz") for s in S8]
        r8 = run(P, Bq, inh_lp, load_ck)
        r1 = [run([p], [q], inh_lp, load_ck) for p, q in zip(P, Bq)]
        ck[f"step{a}_vs_step{b}"] = {"n8": {"class": r8["class"], **{k: f(r8) for k, f in STATS.items()},
                                            "structural_criterion": r8["structural_criterion"]},
                                     "n1": {k: v for k, v in summarise(r1).items() if k in ("classes", "structural_criterion_rate")}}
        print("N1", a, b, ck[f"step{a}_vs_step{b}"]["n8"]["class"], ck[f"step{a}_vs_step{b}"]["n1"]["classes"])
    res["null"]["N1_checkpoints"] = ck

    # N2 in-house seed vs seed
    r1 = [run([bdir(s)], [bdir(t)], inh_lp) for s, t in itertools.permutations(S20, 2)]
    res["null"]["N2_inhouse_seed_n1"] = summarise(r1)
    rng = np.random.default_rng(0); r2 = []
    for _ in range(200):
        s = rng.permutation(S20)[:4]
        r2.append(run([bdir(s[0]), bdir(s[1])], [bdir(s[2]), bdir(s[3])], inh_lp))
    res["null"]["N2_inhouse_seed_n2"] = summarise(r2)
    print("N2 n1", res["null"]["N2_inhouse_seed_n1"]["classes"], " n2", res["null"]["N2_inhouse_seed_n2"]["classes"])

    # N3 Yang within-family seed vs seed
    yl = np.load(AA.UNI / "yang.npz")["logprob"]
    fams = {"linear_only": (96, 128), "linear_only_chunk": (0, 96, 128), "linear_dyck_chunk": (0, 96, 128), "TPT_10Mf": (96, 128)}
    r3 = []
    for f, seeds in fams.items():
        for s, t in itertools.permutations(seeds, 2):
            r3.append(run([str(AA.EXT / f"{f}_{s}")], [str(AA.EXT / f"{f}_{t}")], yl))
    res["null"]["N3_yang_seed_n1"] = summarise(r3)
    print("N3", res["null"]["N3_yang_seed_n1"]["classes"])

    # primary pairs placed in the nulls
    audit = json.load(open(AA.EXT / "audit.json"))["pairs"]
    for nm, nulls in (("M1", ["N2_inhouse_seed_n1"]), ("Y2", ["N2_inhouse_seed_n2", "N3_yang_seed_n1"])):
        r = audit[nm]; obs = {k: f(r) for k, f in STATS.items() if k != "R2crit"}
        res["primary"][nm] = {"class_prereg": r["class"], "observed": obs,
                              "upper_tail_share": {n: {k: tail(res["null"][n][k], v) for k, v in obs.items()} for n in nulls}}
        print(nm, obs, res["primary"][nm]["upper_tail_share"])
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "calibration.json", "w"), indent=1, default=float)
    print("written", OUT / "calibration.json")


if __name__ == "__main__":
    main()
