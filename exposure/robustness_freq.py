r"""Word-frequency robustness controls for the critical-token result (exploratory, phase 4).
See exposure/PLAN_robustness.md. Re-runnable; CPU only. Needs `tokenizers`, numpy, scipy, pandas
(run with the Windows python if WSL python lacks them).

Outputs (results/exposure/robustness/):
  unigram_50pct.npz, unigram_25pct.npz   add-one smoothed log unigram probability per token id
  per_paradigm.csv                       unigram / baseline / real accuracy (raw and SLOR) per paradigm
  summary.json                           contrasts, exchange fits, correlations, ties
"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))
from analyze_exposure import classify, CONTRASTS          # noqa: E402
OUT = ROOT / "results" / "exposure" / "robustness"
OUT.mkdir(parents=True, exist_ok=True)


def critical_mask(a, b):          # same as score_pairs.critical_mask
    excess = Counter(a) - Counter(b); mask = []
    for t in a:
        if excess[t] > 0: mask.append(True); excess[t] -= 1
        else: mask.append(False)
    return mask


def unigram(frac):
    tok = Tokenizer.from_file(str(ROOT / "phase1/tokenizer/tokenizer.json"))
    tok.enable_truncation(max_length=128)
    special = {tok.token_to_id(t) for t in ["[CLS]", "[SEP]", "[PAD]"]}
    path = ROOT / f"data/subsampled/childes_{frac}pct/ao-childes.txt"
    lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    V = tok.get_vocab_size(); counts = np.zeros(V, dtype=np.int64)
    for i in range(0, len(lines), 10000):
        for e in tok.encode_batch(lines[i:i + 10000]):
            ids = np.array(e.ids); counts += np.bincount(ids, minlength=V)
    keep = np.array([i not in special for i in range(V)])
    c = np.where(keep, counts + 1, 0).astype(float)
    lp = np.full(V, -np.inf); lp[keep] = np.log(c[keep] / c.sum())
    np.savez(OUT / f"unigram_{frac}pct.npz", logprob=lp, counts=counts, n_sentences=len(lines))
    print(f"unigram {frac}%: {len(lines)} sentences, {counts.sum()} tokens"); return lp


def split(flat, lens):
    return np.split(flat, np.cumsum(lens)[:-1])


def main():
    spec = json.load(open(ROOT / "exposure/items.json", encoding="utf-8")); items = spec["items"]
    key = np.array([f"{x['bench']}/{x['paradigm']}" for x in items]); paradigms = sorted(set(key))
    pidx = pd.read_csv(ROOT / "results/exposure/paradigm_index.csv").set_index("paradigm")
    lp50, lp25 = unigram(50), unigram(25)

    # token ids (identical for all models) from one baseline run
    ref = ROOT / "results/phase1_direct/50pct_baseline_seed_2101/exposure_tokens.npz"
    z = np.load(ref)
    G = split(z["good_ids"].astype(int), z["good_len"]); B = split(z["bad_ids"].astype(int), z["bad_len"])
    n = len(items); assert len(G) == n

    def uni(lp):
        ug = np.array([lp[g].sum() for g in G]); ub = np.array([lp[b].sum() for b in B])
        cg = np.array([lp[g[critical_mask(list(g), list(b))]].sum() for g, b in zip(G, B)])
        cb = np.array([lp[b[critical_mask(list(b), list(g))]].sum() for g, b in zip(G, B)])
        mg = np.array([lp[g].mean() for g in G]); mb = np.array([lp[b].mean() for b in B])
        return {"sum": ug - ub, "crit": cg - cb, "mean": mg - mb}
    U = {50: uni(lp50), 25: uni(lp25)}
    glen = np.array([len(g) for g in G]); blen = np.array([len(b) for b in B])
    ties = np.array([Counter(g.tolist()) == Counter(b.tolist()) for g, b in zip(G, B)])
    lens_differ = glen != blen

    # --- load model runs (50%)
    runs = {}   # cond -> seed -> dict(margin, critical, glp_sum/mean margins)
    for base in ["results/phase1_direct", "results/phase2"]:
        for d in sorted((ROOT / base).glob("50pct_*")):
            f = d / "exposure_pairs.csv.gz"
            if not f.exists(): continue
            cond, seed = classify(d.name)
            if cond is None: continue
            df = pd.read_csv(f)
            assert (df["pair_id"].values == np.array([x["pair_id"] for x in items])).all()
            t = np.load(d / "exposure_tokens.npz")
            gl = split(t["good_lp"].astype(float), t["good_len"]); bl = split(t["bad_lp"].astype(float), t["bad_len"])
            mm = np.array([a.mean() - b.mean() for a, b in zip(gl, bl)])
            runs.setdefault(cond, {})[seed] = {"margin": df["margin"].values, "critical": df["critical"].values, "mmean": mm}
    print({c: len(s) for c, s in runs.items()})
    u = U[50]
    slor = lambda r: r["margin"] - u["sum"]
    slor_mean = lambda r: r["mmean"] - u["mean"]
    mask = {k: key == k for k in paradigms}
    acc = lambda m, k: float(np.mean(m[mask[k]] > 0))

    # --- per paradigm table
    rows = []
    for k in paradigms:
        row = {"paradigm": k, "class": pidx.loc[k, "class"], "critical_word": pidx.loc[k, "critical_word"],
               "is_that": pidx.loc[k, "critical_word"] == "that", "n": int(mask[k].sum()),
               "unigram_acc": float(np.mean(u["sum"][mask[k]] > 0)) + 0.5 * float(np.mean(u["sum"][mask[k]] == 0)),
               "unigram_tie_share": float(np.mean(u["sum"][mask[k]] == 0)),
               "unigram_crit_acc": float(np.mean(u["crit"][mask[k]] > 0)),
               "n_token_ties": int(ties[mask[k]].sum()), "n_len_differ": int(lens_differ[mask[k]].sum())}
        for cond in ["baseline", "real_legacy", "real_corrected"]:
            if cond in runs:
                S = list(runs[cond].values())
                row[f"{cond}_acc"] = float(np.mean([acc(r["margin"], k) for r in S]))
                row[f"{cond}_slor_acc"] = float(np.mean([acc(slor(r), k) for r in S]))
                row[f"{cond}_slormean_acc"] = float(np.mean([acc(slor_mean(r), k) for r in S]))
        row["baseline_critical_mean"] = float(np.mean([r["critical"][mask[k]].mean() for r in runs["baseline"].values()]))
        row["unigram_critical_mean"] = float(u["crit"][mask[k]].mean())
        row["unigram_margin_mean"] = float(u["sum"][mask[k]].mean())
        rows.append(row)
    tab = pd.DataFrame(rows); tab.to_csv(OUT / "per_paradigm.csv", index=False)
    that = tab[tab.is_that]
    summary = {"n_that_paradigms": int(len(that)),
               "that_paradigms": that[["paradigm", "unigram_acc", "baseline_acc", "real_legacy_acc", "real_corrected_acc",
                                       "baseline_slor_acc", "real_legacy_slor_acc"]].round(3).to_dict("records")}

    # --- contrasts on raw vs SLOR accuracy, with exchange predictions
    scorers = {"raw": lambda r: r["margin"], "slor": slor, "slor_mean": slor_mean}
    cellrows = []
    for cond, refc in CONTRASTS:
        if cond not in runs or refc not in runs: continue
        seeds = sorted(set(runs[cond]) & set(runs[refc]))
        for k in paradigms:
            m = mask[k]; cell = {"condition": cond, "reference": refc, "paradigm": k, "class": pidx.loc[k, "class"],
                                 "is_that": bool(pidx.loc[k, "critical_word"] == "that")}
            for nm, sc in scorers.items():
                act, exch = [], []
                for s in seeds:
                    c, r = runs[cond][s], runs[refc][s]
                    mr, mc = sc(r)[m], sc(c)[m]
                    a_r = np.mean(mr > 0); act.append(np.mean(mc > 0) - a_r)
                    if nm == "slor_mean":   # critical term not length-normalised separately: skip exchange
                        continue
                    exch.append(np.mean((mr - r["critical"][m] + c["critical"][m]) > 0) - a_r)
                cell[f"actual_{nm}"] = float(np.mean(act))
                if exch: cell[f"exchange_{nm}"] = float(np.mean(exch))
            cellrows.append(cell)
    cells = pd.DataFrame(cellrows); cells.to_csv(OUT / "cells_slor.csv", index=False)

    def r2(a, p):
        a, p = np.asarray(a), np.asarray(p)
        return float(1 - np.sum((a - p) ** 2) / np.sum((a - a.mean()) ** 2)) if len(a) > 2 else None
    fits = {}
    for bench in ["all", "zorro", "blimp"]:
        for cls in ["all", "critical-token", "other-lexical", "symmetric/other", "order-only"]:
            mk = np.ones(len(cells), bool)
            if bench != "all": mk &= cells.paradigm.str.startswith(bench).values
            if cls != "all": mk &= (cells["class"] == cls).values
            sub = cells[mk]
            if len(sub) < 3: continue
            fits[f"{bench}|{cls}"] = {"n_cells": int(len(sub)),
                                      "r2_raw": r2(sub.actual_raw, sub.exchange_raw), "r2_slor": r2(sub.actual_slor, sub.exchange_slor),
                                      "r_raw": float(np.corrcoef(sub.actual_raw, sub.exchange_raw)[0, 1]) if sub.exchange_raw.std() > 0 else None,
                                      "r_slor": float(np.corrcoef(sub.actual_slor, sub.exchange_slor)[0, 1]) if sub.exchange_slor.std() > 0 else None}
    summary["exchange_fits"] = fits
    keyc = [("real_legacy", "baseline"), ("real_corrected", "baseline"), ("T_that_relabelled", "R")]
    summary["that_contrasts"] = {}
    for cond, refc in keyc:
        s = cells[(cells.condition == cond) & (cells.reference == refc) & cells.is_that]
        if len(s):
            summary["that_contrasts"][f"{cond}-{refc}"] = {
                "mean_d_acc_raw": float(s.actual_raw.mean()), "mean_d_acc_slor": float(s.actual_slor.mean()),
                "mean_d_acc_slor_mean": float(s.actual_slor_mean.mean()),
                "mean_exchange_raw": float(s.exchange_raw.mean()), "mean_exchange_slor": float(s.exchange_slor.mean()),
                "n_paradigms_slor_gain_positive": int((s.actual_slor > 0).sum()),
                "per_paradigm": s[["paradigm", "actual_raw", "actual_slor", "exchange_raw", "exchange_slor"]].round(3).to_dict("records")}
    allc = {}
    for cond, refc in CONTRASTS:
        s = cells[(cells.condition == cond) & (cells.reference == refc)]
        if len(s):
            allc[f"{cond}-{refc}"] = {"mean_abs_shift_slor_vs_raw": float((s.actual_slor - s.actual_raw).abs().mean()),
                                      "corr_raw_slor": float(np.corrcoef(s.actual_raw, s.actual_slor)[0, 1])}
    summary["all_contrasts_shift"] = allc

    # --- critical term vs unigram critical margin (baseline models, mean over seeds)
    bcrit = np.mean([r["critical"] for r in runs["baseline"].values()], axis=0)
    uc = u["crit"]; nz = ~ties
    cc = {"all_pairs": {"pearson": float(stats.pearsonr(uc, bcrit)[0]), "spearman": float(stats.spearmanr(uc, bcrit)[0]),
                        "r2_identity": r2(bcrit, uc), "n": int(n)}}
    ok = nz & (uc != 0)
    cc["pairs_with_nonzero_unigram_crit"] = {"pearson": float(stats.pearsonr(uc[ok], bcrit[ok])[0]), "n": int(ok.sum())}
    thatmask = np.isin(key, that.paradigm.values)
    cc["that_paradigms_pooled"] = {"mean_baseline_critical": float(bcrit[thatmask].mean()), "mean_unigram_critical": float(uc[thatmask].mean()),
                                   "pearson": float(stats.pearsonr(uc[thatmask], bcrit[thatmask])[0]) if uc[thatmask].std() > 0 else None}
    # within-paradigm (centred) correlation
    uc_c = uc.copy(); bc_c = bcrit.copy()
    for k in paradigms:
        uc_c[mask[k]] -= uc[mask[k]].mean(); bc_c[mask[k]] -= bcrit[mask[k]].mean()
    cc["within_paradigm_centred"] = {"pearson": float(stats.pearsonr(uc_c[nz], bc_c[nz])[0])}
    # between-paradigm: paradigm means
    cc["between_paradigm_means"] = {"pearson": float(stats.pearsonr(tab.unigram_critical_mean[tab.n_token_ties < tab.n], tab.baseline_critical_mean[tab.n_token_ties < tab.n])[0])}
    cc["by_class"] = {}
    for cls in sorted(pidx["class"].unique()):
        mk = np.isin(key, tab[tab["class"] == cls].paradigm.values) & nz
        if mk.sum() > 3 and uc[mk].std() > 0:
            cc["by_class"][cls] = {"pearson": float(stats.pearsonr(uc[mk], bcrit[mk])[0]), "n": int(mk.sum())}
    summary["critical_vs_unigram"] = cc

    # --- ties
    t = tab.assign(tie_share=tab.n_token_ties / tab.n)
    summary["ties"] = {"total_pairs_with_identical_token_multisets": int(ties.sum()),
                       "paradigms_with_ties": t[t.n_token_ties > 0][["paradigm", "class", "n_token_ties", "n"]].to_dict("records"),
                       "order_only_paradigms_with_tie_share_lt_0.99": t[(t["class"] == "order-only") & (t.tie_share < 0.99)][["paradigm", "tie_share"]].to_dict("records"),
                       "nonorder_paradigms_with_ties": t[(t["class"] != "order-only") & (t.n_token_ties > 0)][["paradigm", "class", "n_token_ties"]].to_dict("records"),
                       "n_pairs_lengths_differ": int(lens_differ.sum())}
    summary["unigram_accuracy"] = {"mean_over_paradigms": float(tab.unigram_acc.mean()),
                                   "mean_by_class": tab.groupby("class").unigram_acc.mean().to_dict(),
                                   "mean_baseline_by_class": tab.groupby("class").baseline_acc.mean().to_dict(),
                                   "mean_real_legacy_by_class": tab.groupby("class").real_legacy_acc.mean().to_dict()}
    json.dump(summary, open(OUT / "summary.json", "w"), indent=2, default=str)
    print(json.dumps({k: summary[k] for k in ["that_paradigms", "that_contrasts", "critical_vs_unigram", "unigram_accuracy"]}, indent=1, default=str)[:12000])
    print(json.dumps(fits, indent=1)); print(json.dumps(summary["ties"], indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
