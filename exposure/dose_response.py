r"""Inference-time dose-response for critical tokens (exploratory, phase 4).

For critical word w and pair i, k_i = count(w in crit_good_tokens) - count(w in crit_bad_tokens).
Shifting log p(w) by delta nats at w's critical positions gives margin_i(delta) = margin_i + delta * k_i.
  curves.csv        accuracy(delta), delta in -4..4 step 0.1, baseline models (seed mean, t 95% CI over seeds)
  matched_dose.csv  per (contrast, paradigm): observed mean shift in log p(w) (good side, bad side, pooled),
                    predicted d_acc from the reference model's own margins vs actual d_acc
  summary.json      checks and headline rows
Dose positions: token positions whose id equals w's id, in pairs with k != 0 (all such positions, both members;
w present in both members of a pair counts on both sides).
Usage: python exposure/dose_response.py
"""
import csv, gzip, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_exposure import classify, CONTRASTS

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "exposure" / "dose_response"
DELTAS = np.round(np.arange(-40, 41) * 0.1, 1)
CRIT_WORDS = ["that", "only", "than", "ever", "who", "not", "no", "a", "?"]
HEADLINE_PARADIGMS = ["zorro/filler-gap-wh_question_object", "blimp/wh_vs_that_with_gap", "blimp/wh_questions_object_gap"]
HEADLINE_CONTRASTS = [("real_legacy", "baseline"), ("roleperm_4101_legacy", "baseline"), ("T_that_relabelled", "R")]
FIG_ZORRO = ["zorro/filler-gap-wh_question_object", "zorro/filler-gap-wh_question_subject",
             "zorro/npi_licensing-only_npi_licensor", "zorro/quantifiers-superlative"]
FIG_BLIMP = ["blimp/wh_questions_object_gap", "blimp/wh_questions_subject_gap", "blimp/wh_questions_subject_gap_long_distance",
             "blimp/wh_vs_that_no_gap", "blimp/wh_vs_that_no_gap_long_distance", "blimp/wh_vs_that_with_gap",
             "blimp/wh_vs_that_with_gap_long_distance"]


def tci(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return (float(x.mean()), float("nan"), float("nan"))
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return (float(x.mean()), float(x.mean() - h), float(x.mean() + h))


def count_tok(s, w):
    return s.split().count(w)


def read_run(d, wordids):
    """margins (N,), paradigm keys, crit strings, and per-word dose stats from one run directory."""
    rows = []
    with gzip.open(d / "exposure_pairs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append((f"{r['bench']}/{r['paradigm']}", float(r["margin"]), r["crit_good_tokens"], r["crit_bad_tokens"]))
    z = np.load(d / "exposure_tokens.npz")
    N = len(rows)
    out = {}
    for side in ["good", "bad"]:
        ids, lp, ln = z[f"{side}_ids"], z[f"{side}_lp"], z[f"{side}_len"]
        assert len(ln) == N and ids.shape[0] == ln.sum()
        pair = np.repeat(np.arange(N), ln)
        for w, wid in wordids.items():
            m = ids == wid
            out[(side, w)] = (np.bincount(pair[m], weights=lp[m].astype(np.float64), minlength=N), np.bincount(pair[m], minlength=N))
    return rows, out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pidx = {r["paradigm"]: r for r in csv.DictReader(open(ROOT / "results/exposure/paradigm_index.csv", encoding="utf-8"))}
    crit_par = {p: r["critical_word"] for p, r in pidx.items() if r["class"] == "critical-token"}
    assert set(crit_par.values()) <= set(CRIT_WORDS), set(crit_par.values())
    runs = defaultdict(dict); dirs = []
    for base in ["results/phase1_direct", "results/phase2"]:
        for d in sorted((ROOT / base).glob("50pct_*")):
            if (d / "exposure_pairs.csv.gz").exists() and (d / "exposure_tokens.npz").exists():
                c, s = classify(d.name)
                if c:
                    dirs.append((c, s, d))
    needed = {c for pair in CONTRASTS for c in pair}
    data = defaultdict(dict); k_by_word = {}; para = None; vocab0 = None
    for c, s, d in dirs:
        if c not in needed:
            continue
        tj = json.load(open(d / "final_model/tokenizer.json", encoding="utf-8"))["model"]["vocab"]
        if vocab0 is None:
            vocab0 = tj
        elif tj != vocab0:
            raise SystemExit(f"tokenizer differs in {d}")
        wordids = {w: vocab0[w] for w in CRIT_WORDS}
        rows, st = read_run(d, wordids)
        if para is None:
            para = np.array([r[0] for r in rows])
            for w in CRIT_WORDS:
                k_by_word[w] = np.array([count_tok(r[2], w) - count_tok(r[3], w) for r in rows])
        else:
            assert (para == np.array([r[0] for r in rows])).all()
        data[c][s] = {"margin": np.array([r[1] for r in rows]), "stats": st}
    print("conditions:", {c: len(v) for c, v in data.items()})
    paradigms = sorted(set(para)); sl = {p: np.where(para == p)[0] for p in paradigms}

    # ---- checks
    summary = {"checks": {}, "headline": [], "tokenizer_ids": {w: vocab0[w] for w in CRIT_WORDS}}
    zo = sl["zorro/filler-gap-wh_question_object"]
    kz = k_by_word["that"][zo]
    summary["checks"]["zorro_object_n"] = int(len(zo)); summary["checks"]["zorro_object_k_all_plus1"] = bool((kz == 1).all())
    summary["checks"]["zorro_object_k_counts"] = {int(v): int((kz == v).sum()) for v in np.unique(kz)}

    # ---- curves (baseline)
    base = data["baseline"]; bseeds = sorted(base)
    def acc_curve(margin, k):
        return np.array([np.mean(margin + d * k > 0) for d in DELTAS])
    curves = []; max_dev = 0.0; i0 = int(np.where(DELTAS == 0.0)[0][0])
    for p in paradigms:
        words = {"that"} | ({crit_par[p]} if p in crit_par else set())
        for w in sorted(words):
            k = k_by_word[w][sl[p]]
            A = np.array([acc_curve(base[s]["margin"][sl[p]], k) for s in bseeds])    # seeds x deltas
            plain = np.array([np.mean(base[s]["margin"][sl[p]] > 0) for s in bseeds])
            max_dev = max(max_dev, float(np.abs(A[:, i0] - plain).max()))
            for j, d in enumerate(DELTAS):
                m, lo, hi = tci(A[:, j])
                curves.append({"paradigm": p, "class": pidx[p]["class"], "word": w, "own_word": int(p in crit_par and crit_par[p] == w),
                               "delta": float(d), "acc_mean": m, "ci_lo": lo, "ci_hi": hi, "n_seeds": len(bseeds),
                               "mean_k": float(k.mean()), "share_k_nonzero": float((k != 0).mean())})
    summary["checks"]["max_abs_dev_curve_delta0_vs_plain_acc_baseline"] = max_dev
    flat = [c for c in curves if c["word"] == "that" and not c["own_word"] and c["share_k_nonzero"] == 0]
    summary["checks"]["n_paradigms_with_k_zero_everywhere_for_that"] = len({c["paradigm"] for c in flat})
    summary["checks"]["max_range_of_acc_over_delta_for_those"] = max(
        (max(c["acc_mean"] for c in flat if c["paradigm"] == p) - min(c["acc_mean"] for c in flat if c["paradigm"] == p)) for p in {c["paradigm"] for c in flat}) if flat else None
    # all conditions: delta=0 check
    dev_all = 0.0
    for c in data:
        for s in data[c]:
            for p in paradigms:
                mg = data[c][s]["margin"][sl[p]]
                dev_all = max(dev_all, abs(np.mean(mg + 0.0 * k_by_word["that"][sl[p]] > 0) - np.mean(mg > 0)))
    summary["checks"]["max_dev_delta0_all_runs"] = dev_all
    with open(OUT / "curves.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(curves[0])); w_.writeheader(); w_.writerows(curves)

    # ---- matched dose
    def side_mean(st, side, w, idx):
        s_, n_ = st[(side, w)]
        return s_[idx], n_[idx]
    out = []
    for cond, ref in CONTRASTS:
        if cond not in data or ref not in data:
            continue
        seeds = sorted(set(data[cond]) & set(data[ref]))
        for p, w in sorted(crit_par.items()):
            idx = sl[p][k_by_word[w][sl[p]] != 0]
            k = k_by_word[w][idx]
            sh = {"good": [], "bad": [], "pooled": []}; ok = True
            per = {}
            for s in seeds:
                rec = {}
                for side in ["good", "bad"]:
                    a, na = side_mean(data[cond][s]["stats"], side, w, idx); b, nb = side_mean(data[ref][s]["stats"], side, w, idx)
                    rec[side] = (a.sum(), na.sum(), b.sum(), nb.sum())
                per[s] = rec
            def delta_for(s, side):
                rc = per[s]
                if side == "pooled":
                    cs, cn = rc["good"][0] + rc["bad"][0], rc["good"][1] + rc["bad"][1]
                    rs, rn = rc["good"][2] + rc["bad"][2], rc["good"][3] + rc["bad"][3]
                else:
                    cs, cn, rs, rn = rc[side]
                return (cs / cn - rs / rn) if cn > 0 and rn > 0 else np.nan
            dsd = {side: np.array([delta_for(s, side) for s in seeds]) for side in ["good", "bad", "pooled"]}
            act = np.array([np.mean(data[cond][s]["margin"][idx] > 0) - np.mean(data[ref][s]["margin"][idx] > 0) for s in seeds])
            # per-seed paired: actual restricted to k!=0 pairs equals whole-paradigm change when all k!=0; report on idx
            for side in ["good", "bad", "pooled"]:
                dobs = float(np.nanmean(dsd[side]))
                if np.isnan(dobs):
                    continue
                pred = np.array([np.mean(data[ref][s]["margin"][idx] + dobs * k > 0) - np.mean(data[ref][s]["margin"][idx] > 0) for s in seeds])
                am, alo, ahi = tci(act); pm, plo, phi = tci(pred); dm, dlo, dhi = tci(act - pred)
                dsm, dslo, dshi = tci(dsd[side])
                ratio = am / pm if abs(pm) > 1e-9 else float("nan")
                rb = np.nan; rlo = rhi = np.nan
                if len(seeds) >= 3:
                    rng = np.random.default_rng(0); rs_ = []
                    for _ in range(2000):
                        ii = rng.integers(0, len(seeds), len(seeds))
                        if abs(pred[ii].mean()) > 1e-9: rs_.append(act[ii].mean() / pred[ii].mean())
                    if rs_: rlo, rhi = np.percentile(rs_, [2.5, 97.5])
                out.append({"condition": cond, "reference": ref, "paradigm": p, "word": w, "dose_side": side,
                            "n_seeds": len(seeds), "n_pairs_k_nonzero": int(len(idx)), "mean_k": float(k.mean()),
                            "delta_obs": dobs, "delta_obs_lo": dslo, "delta_obs_hi": dshi,
                            "d_acc_actual": am, "d_acc_actual_lo": alo, "d_acc_actual_hi": ahi,
                            "d_acc_pred": pm, "d_acc_pred_lo": plo, "d_acc_pred_hi": phi,
                            "diff_actual_minus_pred": dm, "diff_lo": dlo, "diff_hi": dhi,
                            "ratio_actual_over_pred": ratio, "ratio_boot_lo": rlo, "ratio_boot_hi": rhi})
    with open(OUT / "matched_dose.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(out[0])); w_.writeheader(); w_.writerows(out)
    for cond, ref in HEADLINE_CONTRASTS:
        for p in HEADLINE_PARADIGMS:
            for r in out:
                if r["condition"] == cond and r["reference"] == ref and r["paradigm"] == p:
                    summary["headline"].append(r)
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=float)

    print(json.dumps(summary["checks"], indent=1))
    print(f"{'contrast':34s}{'paradigm':40s}{'side':7s}{'dobs':>8s}{'pred':>8s}{'actual':>8s}{'ratio':>7s} [boot]   diff [CI]")
    for r in summary["headline"]:
        print(f"{r['condition']+'-'+r['reference']:34s}{r['paradigm']:40s}{r['dose_side']:7s}{r['delta_obs']:+8.3f}{r['d_acc_pred']:+8.3f}"
              f"{r['d_acc_actual']:+8.3f}{r['ratio_actual_over_pred']:7.2f} [{r['ratio_boot_lo']:.2f},{r['ratio_boot_hi']:.2f}]  "
              f"{r['diff_actual_minus_pred']:+.3f} [{r['diff_lo']:+.3f},{r['diff_hi']:+.3f}] n={r['n_seeds']}")

    # ---- figure
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#D55E00", "#0072B2", "#CC79A7"]
    ls = ["-", "--", "-.", ":", "-", "--", "-."]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, group, title in [(axs[0], FIG_ZORRO, "Zorro critical-token paradigms"), (axs[1], FIG_BLIMP, "BLiMP that-paradigms")]:
        for i, p in enumerate(group):
            w = crit_par[p]
            cc = [c for c in curves if c["paradigm"] == p and c["word"] == w]
            x = [c["delta"] for c in cc]
            ax.plot(x, [c["acc_mean"] for c in cc], color=cols[i], ls=ls[i], lw=1.8, label=f"{p.split('/')[1]} ({w}, k={cc[0]['mean_k']:+.2f})")
            ax.fill_between(x, [c["ci_lo"] for c in cc], [c["ci_hi"] for c in cc], color=cols[i], alpha=0.15, lw=0)
        ax.axhline(0.5, color="grey", lw=0.6); ax.axvline(0, color="grey", lw=0.6)
        ax.set_xlabel("shift in log p(critical word) at its critical positions (nats)"); ax.set_title(title); ax.legend(fontsize=7.5, loc="best")
    axs[0].set_ylabel(f"accuracy (baseline, {len(bseeds)} seeds, 95% t-CI)")
    fig.tight_layout(); fig.savefig(OUT / "dose_response_curves.png", dpi=150)


if __name__ == "__main__":
    main()
