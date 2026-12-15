r"""Word list for the benchmark-tuned arm of nudge/PREREGISTRATION.md (section 5). Exploratory/fixed rule.
Candidates: every token that is a critical token (crit_good/crit_bad_tokens of exposure_pairs.csv.gz) in at least one pair,
purely alphabetic [a-z]+ (a whole word, not a subword or punctuation) and occurring as a complete whitespace word in
exposure/items.json. Shift delta = +1 / -1 nat: margin += delta * k, k = count in good critical - count in bad critical
(as dose_response.py). Score = larger over delta of  sum over paradigms of mean-over-seeds change in paradigm accuracy
(8 Study 1 baselines 50pct_baseline_seed_2101..2108). Also joint effect of the top 5 at their better signs.
Usage: python exposure/benchmark_tuned_words.py
"""
import csv, gzip, json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/exposure/robustness/benchmark_tuned_words.json"

items = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
fullwords = set(w for x in items for s in (x["good"], x["bad"]) for w in s.lower().split())
runs = [ROOT / f"results/phase1_direct/50pct_baseline_seed_{s}" for s in range(2101, 2109)]
margins, para, kk = [], None, []
for d in runs:
    P, M, KG, KB = [], [], [], []
    with gzip.open(d / "exposure_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            P.append(f"{r['bench']}/{r['paradigm']}"); M.append(float(r["margin"]))
            KG.append(Counter(r["crit_good_tokens"].split())); KB.append(Counter(r["crit_bad_tokens"].split()))
    margins.append(np.array(M))
    if para is None:
        para = np.array(P); kk = [g - b for g, b in zip(KG, KB)]
        kgb = [(g, b) for g, b in zip(KG, KB)]
    else:
        assert (para == np.array(P)).all()
margins = np.array(margins)                      # seeds x pairs
paradigms = sorted(set(para)); sl = {p: np.where(para == p)[0] for p in paradigms}
bench = {p: p.split("/")[0] for p in paradigms}
words = set()
for g, b in kgb:
    words |= set(g) | set(b)
cands = sorted(w for w in words if w.isalpha() and w.isascii() and w.islower() and w in fullwords)
print(len(words), "critical tokens;", len(cands), "candidates")
K = {}
for w in cands:
    K[w] = np.array([g[w] - b[w] for g, b in kgb])
base_acc = {p: (margins[:, sl[p]] > 0).mean(1).mean() for p in paradigms}   # mean over seeds

def gain(kvec, delta):
    """per-paradigm mean-over-seeds accuracy change for a (possibly combined) shift vector"""
    out = {}
    for p in paradigms:
        i = sl[p]
        out[p] = float((((margins[:, i] + delta * kvec[i]) > 0).mean(1)).mean() - base_acc[p])
    return out

res = []
for w in cands:
    k = K[w]
    if not k.any(): continue
    idx = np.where(k != 0)[0]; ps = sorted(set(para[idx]))
    sc = {}
    for d in (+1, -1):
        g = {p: gain_p for p, gain_p in ((p, float((((margins[:, sl[p]] + d * k[sl[p]]) > 0).mean(1)).mean() - base_acc[p])) for p in ps)}
        sc[d] = g
    s_pos, s_neg = sum(sc[1].values()), sum(sc[-1].values())
    best = 1 if s_pos >= s_neg else -1
    res.append({"word": w, "score": max(s_pos, s_neg), "sign": best, "sum_plus1": s_pos, "sum_minus1": s_neg,
                "n_pairs_k_nonzero": int(len(idx)), "paradigm_gains": {p: v for p, v in sc[best].items() if abs(v) > 1e-12}})
res.sort(key=lambda r: -r["score"])
top5 = res[:5]
kj = sum(r["sign"] * K[r["word"]] for r in top5)          # joint: each word shifted by sign*1 nat
joint = gain(kj, 1.0)
agg = lambda g, b: float(np.mean([v for p, v in g.items() if bench[p] == b]))
out = {"rule": __doc__, "n_candidates": len(cands), "top15": [{k: r[k] for k in ["word", "score", "sign", "sum_plus1", "sum_minus1", "n_pairs_k_nonzero"]} for r in res[:15]],
       "top5": top5, "joint_top5": {"words": [(r["word"], r["sign"]) for r in top5],
       "sum_gain_all_paradigms": float(sum(joint.values())), "mean_gain_blimp": agg(joint, "blimp"), "mean_gain_zorro": agg(joint, "zorro"),
       "sum_of_individual_scores": float(sum(r["score"] for r in top5)), "per_paradigm": {p: v for p, v in joint.items() if abs(v) > 1e-12}},
       "baseline_mean_acc": {b: float(np.mean([v for p, v in base_acc.items() if bench[p] == b])) for b in ("blimp", "zorro")}}
json.dump(out, open(OUT, "w"), indent=1)
for r in res[:15]: print(f"{r['word']:10s} {r['sign']:+d} score={r['score']:.3f} (+1:{r['sum_plus1']:.3f} -1:{r['sum_minus1']:.3f}) n={r['n_pairs_k_nonzero']}")
print(json.dumps(out["joint_top5"], indent=0)[:600]); print(out["baseline_mean_acc"])
for r in top5: print(r["word"], {p.split('/',1)[1][:30]: round(v,3) for p, v in sorted(r["paradigm_gains"].items(), key=lambda kv: -abs(kv[1]))[:6]})
