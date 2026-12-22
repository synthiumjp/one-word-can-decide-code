"""POST HOC, EXPLORATORY (22 Dec 2026). How much of the published filler-gap gain over shuffled lexicons remains after
relabelling *that*? Corrected loss, seeds 2101-2108, saved zorro_eval.json accuracies only (Appendix A.3)."""
import json, statistics as st
S = range(2101, 2109); T975_7 = 2.3646; Q = "results/phase2/50pct_"
PAR = {"object": "filler-gap-wh_question_object", "subject": "filler-gap-wh_question_subject"}
def acc(d):
    r = {p["paradigm"]: 100 * p["accuracy"] for p in json.load(open(d + "/zorro_eval.json"))["paradigm_results"]}
    v = {k: r[n] for k, n in PAR.items()}; v["both"] = (v["object"] + v["subject"]) / 2; return v
def cond(ts):
    M = [[acc(t.format(s)) for s in S] for t in ts]
    return [{k: st.mean(m[i][k] for m in M) for k in ("object", "subject", "both")} for i in range(len(S))]
C = {"published": cond([Q + "R_real_correct_seed_{}"]), "that_relabelled": cond([Q + "T_that_comp_correct_seed_{}"]),
     "shuffled": cond([Q + f"random_fixed_lex{x}_seed_{{}}" for x in (99, 2026, 31415)])}
out = {"note": "POST HOC exploratory", "means": {c: {k: st.mean(r[k] for r in v) for k in v[0]} for c, v in C.items()}}
for a in ("published", "that_relabelled"):
    for k in ("both", "object", "subject"):
        x = [p[k] - q[k] for p, q in zip(C[a], C["shuffled"])]; m = st.mean(x); h = T975_7 * st.stdev(x) / len(x) ** .5
        out[f"{a}-shuffled:{k}"] = [round(m, 2), round(m - h, 2), round(m + h, 2)]
json.dump(out, open("results/paper_checks/exploratory_relabel_vs_shuffled.json", "w"), indent=1); print(json.dumps(out, indent=1))
