r"""Confirmatory analysis for followup/PLAN_A_FROZEN.md (run once, after all 40 runs are trained and scored).

Arms (seeds 2101-2120, paired): R = results/phase2/50pct_R_real_correct_seed_S, T = .../50pct_T_that_comp_correct_seed_S,
Rdown = results/followup/A/Rdown_seed_S, Tup = results/followup/A/Tup_seed_S.

Per run: acc_obj = share of positive margins in zorro/filler-gap-wh_question_object (exposure scoring);
lp = mean log p(that) at that's critical positions in that paradigm (nudge/analyze_grid.Loader, same definition as the
pilot). pred(X vs Y), per seed: acc_Y(margin_Y + delta * k) - acc_Y(margin_Y), k = count(that in good critical tokens)
- count(that in bad critical tokens), delta = lp(X) - lp(Y) of that seed (the method of exposure/dose_response.py).

HA1  Holm over two one-sided paired t-tests: acc(Rdown)-acc(R) < 0; acc(Tup)-acc(T) > 0.
HA2  ratio mean(actual)/mean(predicted) for Rdown vs R and Tup vs T, 95% percentile bootstrap over seeds (10,000,
     seed 20261210); supported if both CIs lie within [0.5, 1.5].
HA3  adjusted difference actual - pred for Tup vs R (pred from R's margins, delta = lp(Tup)-lp(R)) and for Rdown vs T
     (pred from T's margins, delta = lp(Rdown)-lp(T)); paired TOST against +-5 points for each; supported if both
     equivalent. Raw differences and two-sided t-tests against 0 reported alongside.
Secondary (descriptive): the same contrasts on zorro subject items, the 9 that-paradigms signed by side, the 17
order-only paradigms, overall Zorro and BLiMP (pooled pairs), the remainder (rest) on object items, validation loss,
achieved lp change vs target.
Output: results/followup/A_analysis/{analysis_A.json, report.txt}
Usage: py -3.12 followup/analyze_A.py
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("analyze_grid", ROOT / "nudge" / "analyze_grid.py")
ag = importlib.util.module_from_spec(spec); spec.loader.exec_module(ag)
SEEDS = list(range(2101, 2121))
ZO, ZS = "zorro/filler-gap-wh_question_object", "zorro/filler-gap-wh_question_subject"
OUT = ROOT / "results/followup/A_analysis"
DIRS = {"R": "results/phase2/50pct_R_real_correct_seed_{s}", "T": "results/phase2/50pct_T_that_comp_correct_seed_{s}",
        "Rdown": "results/followup/A/Rdown_seed_{s}", "Tup": "results/followup/A/Tup_seed_{s}"}
TARGET = {"Rdown": -1.21, "Tup": 1.21}


def main():
    items = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
    vocab = json.load(open(ROOT / "phase1/tokenizer/tokenizer.json", encoding="utf-8"))["model"]["vocab"]
    L = ag.Loader(items, vocab["that"])
    pkey = np.array([f"{x['bench']}/{x['paradigm']}" for x in items])
    bench = np.array([x["bench"] for x in items])
    import csv
    idx = list(csv.DictReader(open(ROOT / "results/exposure/paradigm_index.csv", encoding="utf-8")))
    that_pars = sorted(r["paradigm"] for r in idx if r["class"] == "critical-token" and r["critical_word"] == "that")
    order_pars = sorted(r["paradigm"] for r in idx if r["class"] == "order-only")
    sel = {"obj": pkey == ZO, "subj": pkey == ZS, "order": np.isin(pkey, order_pars),
           "zorro_all": bench == "zorro", "blimp_all": bench == "blimp"}
    run = {a: {s: L.load(ROOT / DIRS[a].format(s=s)) for s in SEEDS} for a in DIRS}
    r0 = run["R"][SEEDS[0]]
    k = np.array([ag.count_tok(g, "that") - ag.count_tok(b, "that") for g, b in zip(r0["cg"], r0["cb"])], float)
    side = {p: (1.0 if k[pkey == p].mean() > 0 else -1.0) for p in that_pars}

    def acc(r, m):
        return 100.0 * float((r["margin"][m] > 0).mean())

    def lp(r):
        m = sel["obj"] & (r["tcnt"] > 0)
        return float(r["tsum"][m].sum() / r["tcnt"][m].sum())

    def pred(x, y, m):
        d = lp(x) - lp(y)
        return 100.0 * float(((y["margin"][m] + d * k[m]) > 0).mean() - (y["margin"][m] > 0).mean())

    def that_signed(r):
        return float(np.mean([side[p] * acc(r, pkey == p) for p in that_pars]))

    def rest_obj(r):
        return float((r["margin"][sel["obj"]] - r["critical"][sel["obj"]]).mean())

    res = {"seeds": SEEDS, "dirs": DIRS}
    # achieved lp shifts
    res["lp_shift"] = {}
    for a, ref in (("Rdown", "R"), ("Tup", "T"), ("T", "R")):
        v = [lp(run[a][s]) - lp(run[ref][s]) for s in SEEDS]
        res["lp_shift"][f"{a}-{ref}"] = {"mean": float(np.mean(v)), "ci95": ag.tci(v), "target": TARGET.get(a)}
        if a in TARGET:   # PLAN_A section 6: an arm reaching less than half its target is under-dosed
            res["lp_shift"][f"{a}-{ref}"]["under_dosed"] = bool(abs(np.mean(v)) < 0.5 * abs(TARGET[a]) or np.sign(np.mean(v)) != np.sign(TARGET[a]))
    # HA1
    d_R = np.array([acc(run["Rdown"][s], sel["obj"]) - acc(run["R"][s], sel["obj"]) for s in SEEDS])
    d_T = np.array([acc(run["Tup"][s], sel["obj"]) - acc(run["T"][s], sel["obj"]) for s in SEEDS])
    t1, p1 = ag.ttest_one_sided(d_R, "less"); t2, p2 = ag.ttest_one_sided(d_T, "greater")
    adj = ag.holm([p1, p2])
    res["HA1"] = {"Rdown-R": {"mean_points": float(d_R.mean()), "ci95": ag.tci(d_R), "t": t1, "p": p1, "p_holm": adj[0]},
                  "Tup-T": {"mean_points": float(d_T.mean()), "ci95": ag.tci(d_T), "t": t2, "p": p2, "p_holm": adj[1]},
                  "supported": bool(adj[0] < .05 and adj[1] < .05)}
    # HA2
    rng = np.random.default_rng(20261210)
    res["HA2"] = {}
    for a, ref, d in (("Rdown", "R", d_R), ("Tup", "T", d_T)):
        pr = np.array([pred(run[a][s], run[ref][s], sel["obj"]) for s in SEEDS])
        bs = []
        for _ in range(10000):
            i = rng.integers(0, len(SEEDS), len(SEEDS))
            if pr[i].mean() != 0:
                bs.append(d[i].mean() / pr[i].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res["HA2"][f"{a}-{ref}"] = {"actual_points": float(d.mean()), "predicted_points": float(pr.mean()),
                                    "ratio": float(d.mean() / pr.mean()), "ratio_ci95": [float(lo), float(hi)],
                                    "within_0.5_1.5": bool(lo >= 0.5 and hi <= 1.5)}
    res["HA2"]["supported"] = all(v["within_0.5_1.5"] for v in res["HA2"].values())
    # HA3
    res["HA3"] = {}
    for a, ref in (("Tup", "R"), ("Rdown", "T")):
        raw = np.array([acc(run[a][s], sel["obj"]) - acc(run[ref][s], sel["obj"]) for s in SEEDS])
        pr = np.array([pred(run[a][s], run[ref][s], sel["obj"]) for s in SEEDS])
        adjd = raw - pr
        t = stats.ttest_1samp(adjd, 0.0)
        tr = stats.ttest_1samp(raw, 0.0)
        res["HA3"][f"{a}-{ref}"] = {"raw_points": float(raw.mean()), "raw_ci95": ag.tci(raw), "raw_p_two_sided": float(tr.pvalue),
                                    "predicted_points": float(pr.mean()), "adjusted_points": float(adjd.mean()),
                                    "adjusted_ci95": ag.tci(adjd), "adjusted_p_two_sided": float(t.pvalue),
                                    "tost_5": ag.tost(adjd, 5.0)}
    res["HA3"]["supported"] = all(v["tost_5"]["equivalent"] for k_, v in res["HA3"].items() if k_ != "supported")
    # secondary
    sec = {}
    for a, ref in (("Rdown", "R"), ("Tup", "T"), ("Tup", "R"), ("Rdown", "T"), ("T", "R")):
        e = {}
        for nm, f in (("subj", lambda r: acc(r, sel["subj"])), ("that_signed", that_signed),
                      ("order_only", lambda r: acc(r, sel["order"])), ("zorro_all", lambda r: acc(r, sel["zorro_all"])),
                      ("blimp_all", lambda r: acc(r, sel["blimp_all"])), ("rest_obj_nats", rest_obj)):
            v = [f(run[a][s]) - f(run[ref][s]) for s in SEEDS]
            e[nm] = {"mean": float(np.mean(v)), "ci95": ag.tci(v)}
        sec[f"{a}-{ref}"] = e
    res["secondary"] = sec
    vl = {}
    for a in DIRS:
        v = []
        for s in SEEDS:
            f = ROOT / DIRS[a].format(s=s) / "training_log.json"
            if f.exists():
                v.append(json.load(open(f, encoding="utf-8-sig")).get("best_val_loss"))
        vl[a] = float(np.mean([x for x in v if x is not None])) if v else None
    res["val_loss_mean"] = vl
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis_A.json").write_text(json.dumps(res, indent=1))
    lines = [f"HA1 {res['HA1']}", f"HA2 {res['HA2']}", f"HA3 {res['HA3']}", f"lp_shift {res['lp_shift']}"]
    (OUT / "report.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
