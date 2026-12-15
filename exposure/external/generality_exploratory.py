r"""POST HOC exploratory analyses after the third independent review (AUDIT_DEVIATIONS D9). Not part of GENERALITY_PLAN.md.

  py -3.12 exposure/external/generality_exploratory.py   -> results/exposure/external/generality/exploratory/exploratory.json

X1 FM1 robustness (planned scoring, BOS <|endoftext|>): leave-one-seed-out gains; BLiMP and Zorro seed CIs; rest-scored gain
   seed CI; gain by paradigm class; exchange-predicted overall gain (B margin with P's critical term) with seed CI.
X2 FM1 and its 5-vs-5 null rescored with '.' as the context token (the FM tokenizer has no newline token and the training
   text never contains <|endoftext|>, so id 0 is an untrained embedding): same outputs as the planned analysis plus X1.
X3 ST reversed: Baseline as P against each curriculum/stacking method as B (n = 7), section-5 class. A specificity check:
   none of these differences is structural.
All through analyze_audit.analyze_pair, unchanged.
"""
import itertools, json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "exposure/external"))
import analyze_audit as AA
import run_generality as RG

GEN = ROOT / "results/exposure/external/generality"
DOT = ROOT / "results/exposure/external/generality_bosdot"
OUT = GEN / "exploratory"


def main():
    items = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
    pidx = pd.read_csv(ROOT / "results/exposure/paradigm_index.csv").set_index("paradigm")
    bench = np.array([x["bench"] for x in items])
    uni = {"FM": np.load(AA.UNI / "gen_fm.npz")["logprob"], "ST": np.load(AA.UNI / "gen_st.npz")["logprob"]}
    cache, real = {}, AA.load_run
    def cached(d, it):
        if d not in cache: cache[d] = real(d, it)
        return cache[d]
    AA.load_run = cached
    run = lambda P, B, fam, nm="x": AA.analyze_pair(nm, {"P": P, "B": B}, items, pidx, uni[fam])

    def fm_detail(root):
        s9 = list(RG.FM10["mask"])
        P = [str(root / f"fm10_mask_s{s}") for s in s9]; B = [str(root / f"fm10_nomask_s{s}") for s in s9]
        r, prow = run(P, B, "FM", "FM1")
        pr = [cached(p, items) for p in P]; br = [cached(b, items) for b in B]
        acc = lambda m, sel: 100 * float(np.mean(m[sel] > 0))
        allm = np.ones(len(items), bool)
        per = {"all": [], "blimp": [], "zorro": [], "rest": [], "exchange_pred": []}
        for p, b in zip(pr, br):
            per["all"].append(acc(p["margin"], allm) - acc(b["margin"], allm))
            per["blimp"].append(acc(p["margin"], bench == "blimp") - acc(b["margin"], bench == "blimp"))
            per["zorro"].append(acc(p["margin"], bench == "zorro") - acc(b["margin"], bench == "zorro"))
            per["rest"].append(acc(p["margin"] - p["critical"], allm) - acc(b["margin"] - b["critical"], allm))
            per["exchange_pred"].append(acc(b["margin"] - b["critical"] + p["critical"], allm) - acc(b["margin"], allm))
        out = {k: {"mean": float(np.mean(v)), "seed_ci": AA.tci(v), "per_seed": v} for k, v in per.items()}
        out["leave_one_seed_out_all"] = {str(s): float(np.mean([x for j, x in enumerate(per["all"]) if j != i])) for i, s in enumerate(s9)}
        df = pd.DataFrame(prow)
        out["gain_by_paradigm_class_points"] = {c: 100 * float(g["d_acc_actual"].mean()) for c, g in df.groupby("class")}
        out["n_paradigms_by_class"] = {c: int(len(g)) for c, g in df.groupby("class")}
        out["class"] = r["class"]; out["A"] = [r["A1"], r["A2"], r["A3"], r["structural_criterion"]]
        out["R2crit"] = r["D2"]["r2_critical_forward"]; out["D3"] = r["D3"]["mean_points"]; out["D3_ci"] = r["D3"]["ci"]
        out["D4"] = r["D4"]["mean_points"]
        b10 = [str(root / f"fm10_nomask_s{s}") for s in RG.FM10["nomask"]]
        nl = [run([b10[i] for i in g], [b10[i] for i in range(10) if i not in g], "FM")[0] for g in itertools.combinations(range(10), 5)]
        ng = np.array([x["D1"]["overall_all_points"] for x in nl]); nr = np.array([x["D5"]["rest_gain_points"] for x in nl])
        nb = np.array([x["D1"]["blimp_points"] for x in nl]); n4 = np.array([x["D4"]["mean_points"] for x in nl])
        out["null_5v5"] = {"classes": dict(Counter(x["class"] for x in nl)), "gain_max": float(ng.max()), "rest_max": float(nr.max()),
                           "blimp_max": float(nb.max()), "D4_max": float(n4.max()),
                           "tail_gain": float(np.mean(ng >= out["all"]["mean"])), "tail_rest": float(np.mean(nr >= out["rest"]["mean"])),
                           "tail_blimp": float(np.mean(nb >= out["blimp"]["mean"])), "tail_D4": float(np.mean(n4 >= out["D4"]))}
        return out

    res = {"note": __doc__.split("All through")[0].strip()}
    res["X1_FM1_planned_scoring"] = fm_detail(GEN)
    res["X2_FM1_bos_dot"] = fm_detail(DOT)
    for k in ("X1_FM1_planned_scoring", "X2_FM1_bos_dot"):
        x = res[k]
        print(k, x["class"], "all", round(x["all"]["mean"], 2), [round(c, 2) for c in x["all"]["seed_ci"]], "blimp", round(x["blimp"]["mean"], 2),
              [round(c, 2) for c in x["blimp"]["seed_ci"]], "rest", round(x["rest"]["mean"], 2), "exch", round(x["exchange_pred"]["mean"], 2),
              "D4", round(x["D4"], 2), "null", x["null_5v5"]["classes"], "gmax", round(x["null_5v5"]["gain_max"], 2),
              "LOO min", round(min(x["leave_one_seed_out_all"].values()), 2), x["gain_by_paradigm_class_points"])
    st = {}
    for m in RG.ST_METHODS[1:]:
        r = run([str(GEN / f"st_Baseline_s{s}") for s in RG.ST_SEEDS], [str(GEN / f"st_{m}_s{s}") for s in RG.ST_SEEDS], "ST")[0]
        st[m] = {"class": r["class"], "gain": r["D1"]["overall_all_points"], "R2crit": r["D2"]["r2_critical_forward"],
                 "A": [r["A1"], r["A2"], r["A3"], r["structural_criterion"]], "D4": r["D4"]["mean_points"], "rest": r["D5"]["rest_gain_points"]}
        print("X3", m, st[m]["class"], round(st[m]["gain"], 2), "R2", round(st[m]["R2crit"], 2), "D4", round(st[m]["D4"], 2), "rest", round(st[m]["rest"], 2))
    res["X3_ST_reversed"] = {"per_method": st, "classes": dict(Counter(v["class"] for v in st.values()))}
    print("X3 classes", res["X3_ST_reversed"]["classes"])
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "exploratory.json", "w"), indent=1, default=float)
    print("written", OUT / "exploratory.json")


if __name__ == "__main__":
    main()
