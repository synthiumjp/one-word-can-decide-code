r"""Analysis for followup/PLAN_B_FROZEN.md.

Two modes, each run once:
  --power   HB1 power simulation; reads ONLY the 20 masked baselines (set 'base'). Run before any other set is scored.
  (none)    the full analysis, after every set is scored (including Plan A's arms).

Per model and quadruple q (cells nn, fg, ng, fn; pairs nogap = nn vs fn, gap = fg vs ng, from score_B / score_external):
  balanced margin b_q = margin_nogap + margin_gap = S(nn)+S(fg)-S(ng)-S(fn)   (equals the licensing interaction I)
  balanced accuracy  = 100 * mean(b_q > 0)
  unbalanced accuracy = 100 * mean of (margin_nogap > 0) and (margin_gap > 0) over quadruples; also each pair type alone
Pooled measures weight the four filler x vocabulary cells equally (1,000 quadruples each).

Two sources of uncertainty, both reported (PLAN_B section 4):
  seeds  t interval over seed pairs (families with >= 3 seed pairs);
  words  content words as a sampled factor: crossed-design moment estimate of the variance of a mean over quadruples
         (word_var: one variance term per word pool - names, animate nouns, inanimate nouns, transitive verbs, each
         per vocabulary - minus the item noise those terms count more than once), t interval with Satterthwaite df.
         Seeds are held fixed (seed means). Embedding verbs and auxiliaries are a fixed frame, not a factor.
         (A product-weight crossed bootstrap was tried first and rejected: it counts item noise about 2^4 times.)
  The interval used for contrast readings is the union of the two (only the word interval for fewer than 3 seed
  pairs). The HB2 gate is about these items, so it uses seeds (t) or, for fewer than 3 seeds, a Wilson interval over
  quadruples; the word interval is reported alongside.
  Equivalence (TOST +-2) requires both: the paired seed TOST at alpha .05 and the word-bootstrap 90% interval within +-2.

Choices where the plan is silent:
  b1 HB1 manipulation check: benchmark-tuned minus baseline, nogap-pair accuracy one-sided t > 0 and gap-pair accuracy
     one-sided t < 0 (alpha .05 each), and both mean changes at least 3 points in size. Reported for all three HB1 arms;
     it gates only the benchmark-tuned arm's reading, as the plan states.
  b2 HB2 family baselines: masked BabyBERTa = the 20 nudge-study baselines; causal GPT-2 = causal_baseline (4 seeds);
     Momen 2023 = transformer_base_final_2; Momen 2024 = tf_babylm_1; Yang Dyck = linear_only_chunk (3); Yang
     tree-planted = linear_only (3); fleeting memory = fm10_nomask (9, bos 0); Pythia = pp_baseline (3); Mita =
     mita_baseline_seed0.
  b3 Yang seeds are paired by label (0, 96, 128); Pythia by seed; fleeting memory by seed suffix.
  b4 HB5 difference = gain(familiar) - gain(held-out); seed interval over seed pairs; word interval from the two
     vocabularies' variances added (disjoint words), Welch-Satterthwaite df.
  b5 Expected model counts are asserted per contrast; missing models are listed in the output, never silently dropped.
Output: results/followup/B_analysis/{analysis_B.json, report.txt}  (power: power_B.json)
Usage: py -3.12 followup/analyze_B.py [--power]
"""
import argparse, csv, gzip, json, math, re
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
LOCAL, EXT = ROOT / "results/followup/B/local", ROOT / "results/followup/B/external"
OUT = ROOT / "results/followup/B_analysis"
CELLS = [("what", "familiar"), ("what", "heldout"), ("who", "familiar"), ("who", "heldout")]
BSEED, MARGIN = 20261210, 2.0
SHA = json.load(open(ROOT / "followup/items_B_pairs.json", encoding="utf-8"))["items_sha256"]
KEYS = ("balanced", "unbalanced", "nogap_pair", "gap_pair", "interaction_nats")


# ------------------------------------------------------------------------------------------------ loading
def load(name):
    d = (LOCAL / name) if (LOCAL / name / "meta.json").exists() else (EXT / name)
    meta = json.load(open(d / "meta.json", encoding="utf-8"))
    assert meta["items_sha256"] == SHA, f"{name}: scored on other items"
    f = d / ("B_pairs.csv.gz" if (d / "B_pairs.csv.gz").exists() else "exposure_pairs.csv.gz")
    ng, g, cell = {}, {}, {}
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            wh, voc, kind = r["paradigm"].split("_")
            i = int(r["pair_id"])
            (ng if kind == "nogap" else g)[i] = float(r["margin"])
            cell[i] = (wh, voc)
    idx = sorted(ng)
    assert idx == list(range(4000)) and sorted(g) == idx, name
    m_ng, m_g = np.array([ng[i] for i in idx]), np.array([g[i] for i in idx])
    c = np.array([CELLS.index(cell[i]) for i in idx])
    assert (c == CELL).all(), f"{name}: cell layout differs from items_B.json"
    b = m_ng + m_g
    x = {"balanced": 100.0 * (b > 0), "unbalanced": 50.0 * ((m_ng > 0).astype(float) + (m_g > 0)),
         "nogap_pair": 100.0 * (m_ng > 0), "gap_pair": 100.0 * (m_g > 0), "interaction_nats": b}
    return x


# quadruple layout and word slots, from the item file (pair_id = quadruple index)
QUADS = json.load(open(ROOT / "followup/items_B.json", encoding="utf-8"))["quads"]
CELL = np.array([CELLS.index((q["filler"], q["vocab"])) for q in QUADS])
VOC = np.array([q["vocab"] for q in QUADS])


def _word_slots():
    W = json.load(open(ROOT / "followup/items_B_words.json", encoding="utf-8"))
    pools = {}
    for cat in ("names", "animate", "inanimate", "verbs"):
        for voc in ("familiar", "heldout"):
            pools[f"{cat}/{voc}"] = W["pools"][cat][voc]
    pools["embed"], pools["aux"] = W["embed"], W["aux"]
    gid, owner = {}, []
    for p, ws in pools.items():
        for w in ws:
            gid[(p, w)] = len(owner); owner.append(p)
    slots = np.zeros((len(QUADS), 6), int)
    for k, q in enumerate(QUADS):
        t = q["nn"].split(); i = t.index("that"); voc = q["vocab"]
        n2pool = "inanimate" if q["filler"] == "what" else "animate"
        slots[k] = [gid[(f"names/{voc}", t[0])], gid[("embed", " ".join(t[1:i]))], gid[(f"animate/{voc}", t[i + 2])],
                    gid[("aux", t[i + 3])], gid[(f"verbs/{voc}", t[i + 4])], gid[(f"{n2pool}/{voc}", t[i + 6])]]
    return pools, np.array(owner), slots


_POOLS, _OWNER, SLOTS_ALL = _word_slots()
CONTENT = [p for p in _POOLS if p not in ("embed", "aux")]
POOL_IDS = list(range(len(CONTENT)))
_pidx = {p: i for i, p in enumerate(CONTENT)}
POOL_OF = np.array([_pidx.get(o, -1) for o in _OWNER])
SLOTS = SLOTS_ALL[:, [0, 2, 4, 5]]          # name, subject noun, verb, object noun (content words)
NWORDS = len(_OWNER)


def word_var(dvec, voc=None):
    """Variance of the mean of a per-quadruple vector over the subset, with words as a sampled factor.

    Crossed-design moment estimate (each content-word pool is a random factor): for pool p, with T_w the summed
    deviation (d_q - mean) over the quadruple slots holding word w, V_p = n_p/(n_p-1) * sum_w T_w^2 / N^2;
    V_items = N/(N-1) * sum_q (d_q - mean)^2 / N^2. Every quadruple fills 4 content-word slots, so its own noise enters
    each V_p once: V = sum_p V_p - 3 V_items (floored at max V_p and at V_items). Degrees of freedom: Satterthwaite
    over the pool terms. Embedding verbs and auxiliaries are a fixed frame shared by both vocabularies, not a factor.
    Returns (mean, V, df)."""
    m = mask_of(voc); d = dvec[m]; N = len(d); dev = d - d.mean()
    sl = SLOTS[m]
    vi = N / (N - 1) * float((dev ** 2).sum()) / N ** 2
    comps = []
    for p in POOL_IDS:
        T = np.zeros(NWORDS)
        for j in range(sl.shape[1]):
            sel = POOL_OF[sl[:, j]] == p
            np.add.at(T, sl[sel, j], dev[sel])
        used = np.unique(sl[POOL_OF[sl] == p])
        if len(used) >= 2:
            comps.append((len(used) / (len(used) - 1) * float((T[used] ** 2).sum()) / N ** 2, len(used) - 1))
    vp = [c[0] for c in comps]
    V = max(sum(vp) - 3 * vi, max(vp + [0.0]), vi)
    den = sum(c[0] ** 2 / c[1] for c in comps)
    df = (sum(vp) ** 2 / den) if den > 0 else float(N - 1)
    return float(d.mean()), V, max(df, 1.0)


def word_ci(dvec, voc=None, level=.95, other=None):
    """CI of the subset mean (or of mean(voc) - mean(other) for two disjoint vocabularies)."""
    mu, V, df = word_var(dvec, voc)
    if other is not None:
        mu2, V2, df2 = word_var(dvec, other)
        dfs = (V + V2) ** 2 / (V ** 2 / df + V2 ** 2 / df2) if V + V2 > 0 else df
        mu, V, df = mu - mu2, V + V2, dfs
    h = stats.t.ppf(.5 + level / 2, df) * math.sqrt(V)
    return [float(mu - h), float(mu + h)], float(df)


_cache = {}


def get(name):
    if name not in _cache:
        _cache[name] = load(name)
    return _cache[name]


def exists(name):
    names = name if isinstance(name, tuple) else (name,)
    return all((LOCAL / n / "meta.json").exists() or (EXT / n / "meta.json").exists() for n in names)


def xvec(name, key):
    """per-quadruple values; a tuple of names is averaged (e.g. the three shuffled lexicons of one seed)."""
    if isinstance(name, tuple):
        return np.mean([get(n)[key] for n in name], axis=0)
    return get(name)[key]


def mask_of(voc):
    return np.ones(len(QUADS), bool) if voc is None else (VOC == voc)


# ------------------------------------------------------------------------------------------------ stats
def tci(x, level=.95):
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return [float("nan")] * 2
    h = stats.t.ppf(.5 + level / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return [float(x.mean() - h), float(x.mean() + h)]


def t1(x, direction, mu=0.0):
    x = np.asarray(x, float); n = len(x); sd = x.std(ddof=1)
    if sd == 0:
        return float("nan"), (0.0 if ((x.mean() - mu) > 0) == (direction == "greater") and x.mean() != mu else 1.0)
    t = (x.mean() - mu) / (sd / math.sqrt(n))
    return float(t), float(stats.t.sf(t, n - 1) if direction == "greater" else stats.t.cdf(t, n - 1))


def tost_seeds(x, margin=MARGIN):
    _, pl = t1(x, "greater", -margin); _, pu = t1(x, "less", margin)
    return {"n": len(x), "mean": float(np.mean(x)), "ci90": tci(x, .90), "p_tost": max(pl, pu), "equivalent": bool(max(pl, pu) < .05)}


def union(a, b):
    b = [float(x) for x in b]
    if a is None or any(np.isnan(a)):
        return b
    return [float(min(a[0], b[0])), float(max(a[1], b[1]))]


def contrast(meth, base, key="balanced", voc=None):
    """meth, base: lists of model names (or tuples of names to average), paired by position (seed)."""
    expected = len(meth)
    pairs = [(m, b) for m, b in zip(meth, base) if exists(m) and exists(b)]
    out = {"expected_pairs": expected, "n_pairs": len(pairs),
           "missing": [str(x) for x in list(meth) + list(base) if not exists(x)]}
    if not pairs:
        return out
    m = mask_of(voc)
    per = np.array([float(xvec(a, key)[m].mean() - xvec(b, key)[m].mean()) for a, b in pairs])
    dvec = np.mean([xvec(a, key) - xvec(b, key) for a, b in pairs], axis=0)
    c95, dfw = word_ci(dvec, voc); c90, _ = word_ci(dvec, voc, .90)
    out.update({"gain": float(per.mean()), "per_pair": per.round(3).tolist(),
                "ci95_words": c95, "ci90_words": c90, "df_words": dfw})
    if len(pairs) >= 3:
        out["ci95_seeds"] = tci(per)
        out["p_two_sided_seeds"] = float(stats.ttest_1samp(per, 0).pvalue) if per.std() > 0 else float("nan")
        out["tost_seeds"] = tost_seeds(per)
    out["ci95"] = union(out.get("ci95_seeds"), out["ci95_words"])
    words_eq = bool(out["ci90_words"][0] >= -MARGIN and out["ci90_words"][1] <= MARGIN)
    out["equivalent_2"] = bool(words_eq and (out["tost_seeds"]["equivalent"] if "tost_seeds" in out else True))
    return out


def vocab_diff(meth, base, key="balanced"):
    pairs = [(m, b) for m, b in zip(meth, base) if exists(m) and exists(b)]
    if not pairs:
        return {"n_pairs": 0}
    F, H = mask_of("familiar"), mask_of("heldout")
    dv = lambda a, b: xvec(a, key) - xvec(b, key)
    per = np.array([float(dv(a, b)[F].mean() - dv(a, b)[H].mean()) for a, b in pairs])
    dvec = np.mean([dv(a, b) for a, b in pairs], axis=0)
    c95, dfw = word_ci(dvec, "familiar", other="heldout")
    out = {"n_pairs": len(pairs), "familiar_minus_heldout": float(per.mean()), "ci95_words": c95, "df_words": dfw}
    if len(pairs) >= 3:
        out["ci95_seeds"] = tci(per)
    out["ci95"] = union(out.get("ci95_seeds"), out["ci95_words"])
    return out


def per_verb(meth, base, key="balanced"):
    """descriptive: gain per transitive verb (mean over seed pairs)."""
    pairs = [(m, b) for m, b in zip(meth, base) if exists(m) and exists(b)]
    if not pairs:
        return {}
    d = np.mean([xvec(a, key) - xvec(b, key) for a, b in pairs], axis=0)
    verbs = np.array([q["nn"].split()[q["nn"].split().index("that") + 4] for q in QUADS])
    return {f"{v} ({VOC[verbs == v][0]})": float(d[verbs == v].mean()) for v in sorted(set(verbs))}


def level(names, key="balanced"):
    """baseline level of a family (HB2): mean over seeds; gate interval = t over seeds (>= 3) or Wilson over quadruples;
    the word-level interval is reported alongside (not used by the gate)."""
    names = [n for n in names if exists(n)]
    if not names:
        return {"n_seeds": 0}
    v = np.array([float(xvec(n, key).mean()) for n in names])
    c95, dfw = word_ci(np.mean([xvec(n, key) for n in names], axis=0))
    e = {"n_seeds": len(names), "mean": float(v.mean()), "per_seed": v.round(2).tolist(), "ci95_words": c95, "df_words": dfw}
    if len(names) >= 3:
        e["ci95"] = tci(v); e["ci_method"] = "t over seeds"
    else:   # Wilson interval over quadruples (items fixed): the gate asks whether these items register the construction
        k = sum(int((xvec(n, "balanced") > 0).sum()) for n in names)
        e["ci95"] = wilson(k, len(QUADS) * len(names)) if key == "balanced" else None
        e["ci_method"] = "Wilson over quadruples"
    return e


def wilson(k, n):
    z = 1.959964; p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]


# ------------------------------------------------------------------------------------------------ names
def base_names(seeds):
    return [f"base__50pct_baseline_seed_{s}" if s <= 2108 else f"base__baseline_seed_{s}" for s in seeds]


S8, S20 = list(range(2101, 2109)), list(range(2101, 2121))
YS, PPS = (0, 96, 128), (208, 324, 1024)
FMS = [42, 2347, 9, 616, 46674, 6747, 869, 466, 11111]


def power():
    names = base_names(S20)
    assert all(exists(n) for n in names), "not all 20 baselines scored"
    v = np.array([float(xvec(n, "balanced").mean()) for n in names])
    sd = v.std(ddof=1); n = len(v)
    sd_hi = sd * math.sqrt((n - 1) / stats.chi2.ppf(.10, n - 1))
    rng = np.random.default_rng(BSEED)
    res = {"baseline_balanced": v.round(3).tolist(), "sd_run": float(sd), "sd_run_upper90": float(sd_hi), "power_seed_tost": {},
           "note": "seed part of the equivalence test only; the word-bootstrap part is a further requirement"}
    for nseed in (8, 20):
        for lab, s in (("sd", sd), ("sd_upper90", sd_hi)):
            for theta in (0, .5, 1, 1.5):
                hits = [tost_seeds(rng.normal(theta, math.sqrt(2) * s, nseed))["equivalent"] for _ in range(5000)]
                res["power_seed_tost"][f"n{nseed}_{lab}_theta{theta}"] = float(np.mean(hits))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "power_B.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "baseline_balanced"}, indent=1))


def reading(ci, sensitive):
    lo, hi = ci
    if not sensitive:
        return "uninformative (family fails HB2)"
    if lo > 0:
        return "gain on this construction"
    if hi < 0:
        return "loss on this construction"
    if lo >= -MARGIN and hi <= MARGIN:
        return "no gain (interval within +-2)"
    return "inconclusive (interval includes 0 and extends beyond +-2)"


def main_analysis():
    res = {"items_sha256": SHA}
    words = json.load(open(ROOT / "followup/items_B_words.json", encoding="utf-8"))["summary"]
    res["frequency"] = {k: {"n_words_per_vocab": v["n"], "familiar": v["mean_log_freq_familiar"], "heldout": v["mean_log_freq_heldout"],
                            "ratio_familiar_over_heldout": round(math.exp(v["mean_log_freq_familiar"] - v["mean_log_freq_heldout"]), 3)}
                        for k, v in words.items()}
    # HB2 -------------------------------------------------------------------------------------------
    fam = {"masked_babyberta": base_names(S20), "causal_gpt2": [f"C__causal_baseline_seed_{s}" for s in range(2101, 2105)],
           "momen2023": ["P__transformer_base_final_2"], "momen2024": ["P__tf_babylm_1"],
           "yang_dyck": [f"P__linear_only_chunk_{s}" for s in YS], "yang_tpt": [f"P__linear_only_{s}" for s in YS],
           "fleeting_memory": [f"P__fm10_nomask_s{s}" for s in FMS], "pythia_ppt": [f"P__pp_baseline_s{s}" for s in PPS],
           "mita": ["P__mita_baseline_seed0"]}
    hb2 = {}
    for f, names in fam.items():
        e = level(names)
        e["expected_seeds"] = len(names); e["missing"] = [n for n in names if not exists(n)]
        if e["n_seeds"]:
            e["unbalanced"] = level(names, "unbalanced")["mean"]
            e["a_pass"] = bool(e["ci95"][0] > 50)
        hb2[f] = e
    ks = list(range(2109, 2121))
    kn = lambda s, c: f"K__baseline_seed_{s}__{c}"
    kmiss = [kn(s, c) for s in ks for c in (10000, 20000, 30000, 40000, 50000) if not exists(kn(s, c))]
    kk = [s for s in ks if exists(kn(s, 10000)) and exists(kn(s, 50000))]
    k10 = np.array([float(xvec(kn(s, 10000), "balanced").mean()) for s in kk])
    k50 = np.array([float(xvec(kn(s, 50000), "balanced").mean()) for s in kk])
    traj = {c: float(np.mean([xvec(kn(s, c), "balanced").mean() for s in ks if exists(kn(s, c))])) for c in (10000, 20000, 30000, 40000, 50000)}
    tb, pb = t1(k50 - k10, "greater")
    hb2["masked_babyberta"]["b_checkpoints"] = {"n_seeds": len(kk), "missing": kmiss, "trajectory_mean_balanced": traj,
                                                "diff_50k_10k": float((k50 - k10).mean()), "t": tb, "p_one_sided": pb, "b_pass": bool(pb < .05)}
    hb2["masked_babyberta"]["sensitive"] = bool(hb2["masked_babyberta"].get("a_pass") and pb < .05)
    for f in hb2:
        if f != "masked_babyberta":
            hb2[f]["sensitive"] = bool(hb2[f].get("a_pass", False))
    res["HB2"] = hb2
    sens = lambda f: hb2.get(f, {}).get("sensitive", False)
    # HB1 -------------------------------------------------------------------------------------------
    hb1 = {}
    for arm, seeds in (("benchtuned_ANY", S8), ("wrongctx_that_V", S8), ("that_N_lambda_0.003", S20)):
        meth = [f"N__{arm}_seed_{s}" for s in seeds]; base = base_names(seeds)
        e = {k: contrast(meth, base, k) for k in ("balanced", "unbalanced", "nogap_pair", "gap_pair")}
        ng, g = np.array(e["nogap_pair"].get("per_pair", [np.nan])), np.array(e["gap_pair"].get("per_pair", [np.nan]))
        _, p_ng = t1(ng, "greater"); _, p_g = t1(g, "less")
        e["manipulation"] = {"nogap_pair_change": float(ng.mean()), "p_nogap_up": p_ng, "gap_pair_change": float(g.mean()),
                             "p_gap_down": p_g, "passed": bool(p_ng < .05 and p_g < .05 and ng.mean() >= 3 and g.mean() <= -3)}
        e["equivalent_2"] = e["balanced"].get("equivalent_2", False)
        hb1[arm] = e
    bt = hb1["benchtuned_ANY"]
    hb1["benchtuned_reading"] = ("untested (manipulation check failed)" if not bt["manipulation"]["passed"]
                                 else ("immune" if bt["equivalent_2"] else "not shown immune"))
    hb1["supported"] = bool(bt["manipulation"]["passed"]
                            and all(hb1[a]["equivalent_2"] for a in ("benchtuned_ANY", "wrongctx_that_V", "that_N_lambda_0.003")))
    res["HB1"] = hb1
    arms = sorted({re.sub(r"_seed_\d+$", "", p.name[3:]) for p in LOCAL.glob("N__*")})
    res["nudge_arms_descriptive"] = {}
    for a in arms:
        seeds = [s for s in S20 if exists(f"N__{a}_seed_{s}")]
        res["nudge_arms_descriptive"][a] = {k: contrast([f"N__{a}_seed_{s}" for s in seeds], base_names(seeds), k)
                                            for k in ("balanced", "unbalanced")}
    # HB3 -------------------------------------------------------------------------------------------
    real = [f"S1__50pct_real_lambda_0.5_seed_{s}" for s in S8]
    shuf = [tuple(f"S1__50pct_random_lex{l}_lambda_0.5_seed_{s}" for l in (2026, 31415, 99)) for s in S8]
    R = [f"S2__50pct_R_real_correct_seed_{s}" for s in S20]; T = [f"S2__50pct_T_that_comp_correct_seed_{s}" for s in S20]
    hb3 = {"i_real_minus_baseline": contrast(real, base_names(S8)), "ii_real_minus_shuffled": contrast(real, shuf),
           "iii_R_minus_T": contrast(R, T), "iii_R_minus_T_unbalanced": contrast(R, T, "unbalanced")}
    for k in ("i_real_minus_baseline", "ii_real_minus_shuffled", "iii_R_minus_T"):
        if hb3[k].get("n_pairs"):
            hb3[k]["reading"] = reading(hb3[k]["ci95"], sens("masked_babyberta"))
    hb3["interpretable"] = sens("masked_babyberta")
    res["HB3"] = hb3
    W = [f"S2__50pct_W_what_pro_correct_seed_{s}" for s in S20]; P = [f"S2__50pct_P_it_comp_correct_seed_{s}" for s in S20]
    Rd = [f"S2__A_Rdown_seed_{s}" for s in S20]; Tu = [f"S2__A_Tup_seed_{s}" for s in S20]
    res["S2_descriptive"] = {nm: {k: contrast(a, b, k) for k in ("balanced", "unbalanced")}
                             for nm, a, b in (("R-W", R, W), ("R-P", R, P), ("Rdown-R", Rd, R), ("Tup-T", Tu, T),
                                              ("Tup-R", Tu, R), ("Rdown-T", Rd, T))}
    # HB4 -------------------------------------------------------------------------------------------
    comps = {
        "M1 structformer_s1 - transformer (momen2023)": (["P__structformer_s1_final_with_pos"], ["P__transformer_base_final_2"], "momen2023"),
        "M2 structformer_s2 - transformer (momen2023)": (["P__structformer_s2_final_with_pos"], ["P__transformer_base_final_2"], "momen2023"),
        "M3 sf_babylm - tf_babylm (momen2024)": (["P__sf_babylm_1"], ["P__tf_babylm_1"], "momen2024"),
        "M4 sf_ip_babylm - tf_babylm (momen2024)": (["P__sf_ip_babylm_1"], ["P__tf_babylm_1"], "momen2024"),
        "Y1 linear_dyck_chunk - linear_only_chunk": ([f"P__linear_dyck_chunk_{s}" for s in YS], [f"P__linear_only_chunk_{s}" for s in YS], "yang_dyck"),
        "Y2 TPT_10Mf - linear_only": ([f"P__TPT_10Mf_{s}" for s in YS], [f"P__linear_only_{s}" for s in YS], "yang_tpt"),
        "FM fm10_mask - fm10_nomask (bos 0)": ([f"P__fm10_mask_s{s}" for s in FMS], [f"P__fm10_nomask_s{s}" for s in FMS], "fleeting_memory"),
        "FM fm10_mask - fm10_nomask (bos '.')": ([f"P__fm10_mask_s{s}_bosdot" for s in FMS], [f"P__fm10_nomask_s{s}_bosdot" for s in FMS], "fleeting_memory"),
        "PP3 shuffle_dyck - control_shuffle_dyck": ([f"P__pp_shuffle_dyck_steps500_s{s}" for s in PPS], [f"P__pp_control_shuffle_dyck_steps500_s{s}" for s in PPS], "pythia_ppt"),
    }
    for arm in ("shuffle_dyck", "control_shuffle_dyck", "random_numbers", "nca", "music", "c4_ppt"):
        comps[f"PP {arm} - baseline"] = ([f"P__pp_{arm}_steps500_s{s}" for s in PPS], [f"P__pp_baseline_s{s}" for s in PPS], "pythia_ppt")
    for m in ("mp_struct", "shuff_dyck", "universal_v5", "universal_v5_p1"):
        comps[f"Mita {m} - baseline (secondary)"] = ([f"P__mita_{m}_seed0"], ["P__mita_baseline_seed0"], "mita")
    for arm in ("that_N", "benchtuned_high", "benchtuned_low"):
        comps[f"C causal {arm} - baseline"] = ([f"C__causal_{arm}_seed_{s}" for s in range(2101, 2105)],
                                               [f"C__causal_baseline_seed_{s}" for s in range(2101, 2105)], "causal_gpt2")
    hb4, hb5 = {}, {}
    for nm, (a, b, f) in comps.items():
        e = {k: contrast(a, b, k) for k in ("balanced", "unbalanced")}
        e["family_sensitive"] = sens(f)
        if e["balanced"].get("n_pairs"):
            e["reading"] = reading(e["balanced"]["ci95"], sens(f))
        hb4[nm] = e
        hb5[nm] = {"familiar": contrast(a, b, "balanced", "familiar"), "heldout": contrast(a, b, "balanced", "heldout"),
                   "difference": vocab_diff(a, b), "per_verb": per_verb(a, b)}
    for nm, a, b in (("HB3 i real-baseline", real, base_names(S8)), ("HB3 ii real-shuffled", real, shuf),
                     ("HB3 iii R-T", R, T), ("A Rdown-R", Rd, R), ("A Tup-T", Tu, T)):
        hb5[nm] = {"familiar": contrast(a, b, "balanced", "familiar"), "heldout": contrast(a, b, "balanced", "heldout"),
                   "difference": vocab_diff(a, b), "per_verb": per_verb(a, b)}
    res["HB4"], res["HB5"] = hb4, hb5
    missing = sorted({x for sec in (hb3, hb4) for v in sec.values() if isinstance(v, dict)
                      for x in (v.get("missing") or v.get("balanced", {}).get("missing") or [])})
    res["missing_models"] = missing
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis_B.json").write_text(json.dumps(res, indent=1))
    lines = [f"MISSING {len(missing)}: {missing}"]
    lines += [f"HB2 {f}: n={e.get('n_seeds')}/{e.get('expected_seeds')} bal={e.get('mean')} ci={e.get('ci95')} sensitive={e.get('sensitive')}" for f, e in hb2.items()]
    lines += [f"HB1 {a}: gain={hb1[a]['balanced'].get('gain')} eq2={hb1[a]['equivalent_2']} manip={hb1[a]['manipulation']['passed']}" for a in ("benchtuned_ANY", "wrongctx_that_V", "that_N_lambda_0.003")]
    lines += [f"HB1 supported={hb1['supported']} benchtuned={hb1['benchtuned_reading']}"]
    lines += [f"HB3 {k}: gain={v.get('gain')} ci={v.get('ci95')} {v.get('reading', '')}" for k, v in hb3.items() if isinstance(v, dict)]
    lines += [f"HB4 {k}: gain={v['balanced'].get('gain')} ci={v['balanced'].get('ci95')} {v.get('reading')}" for k, v in hb4.items()]
    lines += [f"HB5 {k}: fam-held={v['difference'].get('familiar_minus_heldout')} ci={v['difference'].get('ci95')}" for k, v in hb5.items()]
    (OUT / "report.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--power", action="store_true")
    a = ap.parse_args()
    power() if a.power else main_analysis()
