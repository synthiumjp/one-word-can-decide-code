r"""
Phase 2 pre-registered analysis (see phase2/PREREGISTRATION.md).

Unit of analysis: the training seed. Where an arm has three lexicons, a seed's
score is their mean. All contrasts are paired by seed.

Stage 1 (run after the 32 stage 1 runs have finished):
    py -3.12 phase2\analyze_phase2.py --stage 1
  Tests S1 and writes results\phase2\stage1_decision.json, which fixes the
  scoring mode used by every stage 2 run.

Stage 2 (run after the 60 stage 2 runs have finished):
    py -3.12 phase2\analyze_phase2.py --stage 2

A run that failed twice and is excluded under section 8 of the registration is
listed, one name per line, in results\phase2\excluded_runs.txt. Listed runs
are not waited for; every other planned run must be finished.

--allow-incomplete analyses whatever has finished without writing the stage 1
decision file. It exists for testing; using it on a registered grid is a
deviation.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
ALPHA = 0.05
SEEDS_STAGE1 = list(range(2101, 2109))
SEEDS_STAGE2 = list(range(2101, 2121))
RANDOM_IDS = ["99", "2026", "31415"]
MIN_SEEDS = {1: 6, 2: 16}
NEED = {"random_fixed": 3, "random_legacy": 3}   # lexicons a seed must have to count
INERT_MARGIN = 0.5                        # nats; margin for "unchanged" in section 6
OBJ = "filler-gap-wh_question_object"
SUBJ = "filler-gap-wh_question_subject"
N_BOOT, BOOT_SEED = 10000, 20261123


# ----------------------------------------------------------------- loading ---

def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _metrics(zorro_path, one_token_path):
    z = _read(zorro_path)
    par = {p["paradigm"]: 100.0 * p["accuracy"] for p in z["paradigm_results"]}
    row = {"filler": 100.0 * z["phenomenon_results"]["filler"]["accuracy"],
           "overall": 100.0 * z["overall_accuracy"],
           "sv": 100.0 * z["phenomenon_results"]["agreement_subject_verb"]["accuracy"],
           "dn": 100.0 * z["phenomenon_results"]["agreement_determiner_noun"]["accuracy"],
           "object_acc": par[OBJ], "subject_acc": par[SUBJ]}
    for k, v in z["phenomenon_results"].items():
        row["ph_" + k] = 100.0 * v["accuracy"]
    if one_token_path is not None and Path(one_token_path).exists():
        o = _read(one_token_path)
        if o.get("matches_zorro_eval") is False:
            raise SystemExit(f"{one_token_path}: one-token scoring did not match zorro_eval.json")
        row.update({"term_object": o["object"]["one_token_term"], "that_object": o["object"]["that_logprob"],
                    "wh_object": o["object"]["wh_logprob"], "rest_object": o["object"]["rest_of_margin"],
                    "term_subject": o["subject"]["one_token_term"], "that_subject": o["subject"]["that_logprob"],
                    "wh_subject": o["subject"]["wh_logprob"]})
    return row


def load_phase2(results_dir):
    rows = []
    for meta_path in sorted(Path(results_dir).glob("*/run_meta.json")):
        d = meta_path.parent
        if not (d / "zorro_eval.json").exists() or not (d / "one_token.json").exists():
            continue
        m = _read(meta_path)
        rows.append({"run": d.name, "arm": m["arm"], "lexicon_id": str(m["lexicon_id"]),
                     "unary_mode": m["unary_mode"], "stage": int(m["stage"]), "seed": int(m["seed"]),
                     **_metrics(d / "zorro_eval.json", d / "one_token.json")})
    return pd.DataFrame(rows)


def load_phase1(phase1_dir, one_token_dir):
    """Phase 1A runs at 50% data used as comparators: baseline, real (legacy), random (legacy)."""
    rows = []
    names = {"baseline": "baseline", "real_grammar": "real_legacy", "random_grammar": "random_legacy"}
    for meta_path in sorted(Path(phase1_dir).glob("*/run_meta.json")):
        d = meta_path.parent
        m = _read(meta_path)
        if int(m["data_frac"]) != 50 or m["condition"] not in names or not (d / "zorro_eval.json").exists():
            continue
        rows.append({"run": d.name, "arm": names[m["condition"]], "lexicon_id": str(m["lexicon_id"]),
                     "unary_mode": "legacy", "stage": 0, "seed": int(m["seed"]),
                     **_metrics(d / "zorro_eval.json", Path(one_token_dir) / f"{d.name}.json")})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- stats ---

def per_seed(df, arm, col):
    """Seed-level score. A seed counts only if every run it needs is present with a value
    (three lexicons for the shuffled arms, one run otherwise)."""
    sub = df[df["arm"] == arm]
    if sub.empty or col not in sub:
        return pd.Series(dtype=float)
    g = sub.groupby("seed")[col]
    ok = (g.count() == NEED.get(arm, 1)) & (g.size() == NEED.get(arm, 1))
    return g.mean()[ok]


def clean(o):
    """JSON-safe copy: NaN and infinities become null."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def read_excluded(out_dir):
    f = Path(out_dir) / "excluded_runs.txt"
    if not f.exists():
        return []
    return [l.strip() for l in f.read_text(encoding="utf-8-sig").splitlines()
            if l.strip() and not l.strip().startswith("#")]


def contrast(a, b, alternative="two-sided"):
    """a minus b, paired by seed. alternative: 'greater', 'less' or 'two-sided'."""
    common = sorted(set(a.index) & set(b.index))
    d = (a.loc[common] - b.loc[common]).to_numpy(dtype=float)
    n = len(d)
    out = {"n": n, "seeds": [int(s) for s in common]}
    if n < 3:
        return out
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    t = mean / se if se > 0 else float("nan")
    if alternative == "greater":
        p = float(stats.t.sf(t, n - 1))
    elif alternative == "less":
        p = float(stats.t.cdf(t, n - 1))
    else:
        p = float(2 * stats.t.sf(abs(t), n - 1))
    rng = np.random.default_rng(BOOT_SEED)
    boot = rng.choice(d, size=(N_BOOT, n), replace=True).mean(axis=1)
    try:
        wp = float(stats.wilcoxon(d, alternative=alternative, method="exact").pvalue)
    except ValueError:                      # ties or zeros: exact test not defined
        try:
            wp = float(stats.wilcoxon(d, alternative=alternative).pvalue)
        except ValueError:
            wp = float("nan")
    sign = int((d > 0).sum()) if alternative != "less" else int((d < 0).sum())
    out.update({"mean": mean, "sd": sd, "t": float(t), "df": n - 1, "p": p, "alternative": alternative,
                "ci95_t": [mean - half, mean + half],
                "ci95_boot": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "dz": mean / sd if sd > 0 else float("nan"), "wilcoxon_p": wp,
                "seeds_in_predicted_direction": sign})
    return out


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, running = len(items), {}, 0.0
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adj[k] = running
    return adj


def show(label, c, unit=""):
    if "mean" not in c:
        print(f"  {label:58s} n = {c['n']} (too few paired seeds)")
        return
    extra = f"  p_holm = {c['p_holm']:.4g}" if "p_holm" in c else ""
    print(f"  {label:58s} {c['mean']:+7.2f}{unit}  95% CI [{c['ci95_t'][0]:+.2f}, {c['ci95_t'][1]:+.2f}]"
          f"  t({c['df']}) = {c['t']:.2f}  p = {c['p']:.4g} ({c['alternative']}){extra}  n = {c['n']}")


def failed_twice(out_dir, run):
    """True if the runner's log records at least two failed attempts of this run."""
    log = Path(out_dir) / "grid_log.txt"
    if not log.exists():
        return False
    return sum(f"FAILED {run} :" in line for line in log.read_text(encoding="utf-8-sig", errors="replace").splitlines()) >= 2


def status3(c, margin=None):
    """'inert' (95% CI inside +/-margin), 'active' (CI excludes 0) or 'inconclusive'."""
    margin = INERT_MARGIN if margin is None else margin
    if "ci95_t" not in c:
        return None
    lo, hi = c["ci95_t"]
    if -margin < lo and hi < margin:
        return "inert"
    if lo > 0 or hi < 0:
        return "active"
    return "inconclusive"


def require_complete(df, planned, allow, excluded, out_dir):
    """Returns (missing, excluded_planned). Missing = planned, not excluded, not finished."""
    have = set(df["run"]) if not df.empty else set()
    unknown = sorted(set(excluded) - set(planned))
    excluded_planned = sorted(set(excluded) & set(planned))
    finished_but_excluded = sorted(set(excluded_planned) & have)
    if finished_but_excluded:
        raise SystemExit(f"excluded_runs.txt lists runs that have finished: {finished_but_excluded}")
    not_failed_twice = [r for r in excluded_planned if not failed_twice(out_dir, r)]
    if not_failed_twice:
        raise SystemExit(f"excluded_runs.txt lists runs without two logged failures in grid_log.txt: {not_failed_twice}")
    missing = sorted(set(planned) - have - set(excluded_planned))
    if excluded_planned:
        print(f"Excluded under section 8 ({len(excluded_planned)}): {excluded_planned}")
    if unknown:
        print(f"(excluded_runs.txt also lists {len(unknown)} run(s) not in this stage)", file=sys.stderr)
    if missing:
        print(f"{len(missing)} planned run(s) not finished, e.g. {missing[:4]}", file=sys.stderr)
        if not allow:
            raise SystemExit("Not analysed: the grid is incomplete (see the docstring).")
    return missing, excluded_planned


# ------------------------------------------------------------------ stages ---

def stage1(p2, p1, out_dir, allow, excluded):
    planned = [f"50pct_real_fixed_seed_{s}" for s in SEEDS_STAGE1] + \
              [f"50pct_random_fixed_lex{i}_seed_{s}" for s in SEEDS_STAGE1 for i in RANDOM_IDS]
    s1 = p2[p2["stage"] == 1] if not p2.empty else p2
    missing, excl = require_complete(s1, planned, allow, excluded, out_dir)
    if not s1.empty and set(s1["unary_mode"]) != {"correct"}:
        raise SystemExit("stage 1 runs must all use unary_mode = correct")
    df = pd.concat([s1, p1], ignore_index=True)
    print("=" * 78 + "\nPhase 2, stage 1: does the filler-gap effect survive the corrected scoring?\n" + "=" * 78)
    print("\nRuns per arm:\n" + df.groupby(["arm", "lexicon_id"]).size().to_string())
    cols = ["filler", "object_acc", "subject_acc", "term_object", "overall", "sv", "dn"]
    table = pd.DataFrame({arm: [per_seed(df, arm, c).mean() for c in cols] for arm in
                          ["baseline", "real_legacy", "random_legacy", "real_fixed", "random_fixed"]}, index=cols)
    print("\nMeans over seeds (accuracies in %, term_object in nats):\n" + table.round(2).to_string())

    res = {"missing_runs": missing, "excluded_runs": excl}
    c = contrast(per_seed(df, "real_fixed", "filler"), per_seed(df, "random_fixed", "filler"), "greater")
    res["S1_filler_real_fixed_gt_random_fixed"] = c
    print("\nS1 (decision test), pooled filler-gap accuracy, corrected scoring:")
    show("real_fixed - random_fixed", c, " pp")
    enough = c["n"] >= MIN_SEEDS[1]
    supported = bool(enough and c.get("p", 1.0) < ALPHA)
    mode = "correct" if supported else "legacy"
    print(f"  Decision rule (one-sided p < {ALPHA}, at least {MIN_SEEDS[1]} seeds): "
          f"{'SUPPORTED' if supported else 'NOT SUPPORTED'}  ->  stage 2 uses unary_mode = {mode}")

    print("\nBridge estimates (descriptive, two-sided):")
    bridge = {}
    for col, unit in [("filler", " pp"), ("object_acc", " pp"), ("term_object", " nats"), ("overall", " pp"),
                      ("sv", " pp"), ("dn", " pp")]:
        for a, b in [("real_fixed", "real_legacy"), ("random_fixed", "random_legacy"), ("real_fixed", "baseline"),
                     ("real_fixed", "random_fixed"), ("real_legacy", "random_legacy")]:
            cc = contrast(per_seed(df, a, col), per_seed(df, b, col))
            bridge[f"{col}:{a}-{b}"] = cc
            show(f"{col}: {a} - {b}", cc, unit)
    res["bridge"] = bridge
    res["decision"] = {"S1_supported": supported, "stage2_unary_mode": mode, "enough_seeds": enough}
    decision_path = Path(out_dir) / "stage1_decision.json"
    if missing:
        print("\nIncomplete grid: decision file NOT written.")
    elif decision_path.exists():
        old = _read(decision_path)
        if old.get("stage2_unary_mode") != mode:
            raise SystemExit(f"{decision_path} already exists with mode {old.get('stage2_unary_mode')!r}, but this "
                             f"analysis gives {mode!r}. The file is never overwritten; resolve this by hand and "
                             f"report it as a deviation.")
        print(f"\n{decision_path} already exists with the same mode; left unchanged.")
    else:
        decision_path.write_text(json.dumps(clean({"stage2_unary_mode": mode, "S1_supported": supported,
                                                   "S1": c, "excluded_runs": excl}), indent=2))
        print(f"\nWrote {decision_path}")
    return res, df


def stage2(p2, p1, out_dir, allow, excluded):
    decision_path = Path(out_dir) / "stage1_decision.json"
    if not decision_path.exists():
        raise SystemExit("stage1_decision.json not found: run --stage 1 first")
    mode = _read(decision_path)["stage2_unary_mode"]
    arms = {"R": "real", "T": "that_comp", "W": "what_pro", "P": "it_comp"}
    planned = [f"50pct_{a}_{lex}_{mode}_seed_{s}" for a, lex in arms.items() for s in SEEDS_STAGE2]
    s2 = p2[p2["stage"] == 2] if not p2.empty else p2
    missing, excl = require_complete(s2, planned, allow, excluded, out_dir)
    if not s2.empty and set(s2["unary_mode"]) != {mode}:
        raise SystemExit(f"stage 2 runs must all use unary_mode = {mode} (stage1_decision.json)")
    unknown = sorted(set(s2["run"]) - set(planned)) if not s2.empty else []
    if unknown:
        raise SystemExit(f"unplanned stage 2 runs present: {unknown[:5]}")

    # Earlier real-lexicon runs under the same scoring mode on seeds 2101-2108 (stage 1 or
    # Phase 1A). They are NOT used in any test; they are compared with the new R runs only
    # as a reproducibility check.
    source_arm = "real_fixed" if mode == "correct" else "real_legacy"
    source = p2[p2["arm"] == "real_fixed"] if mode == "correct" else p1[p1["arm"] == "real_legacy"]
    old_r = source[source["seed"].isin(SEEDS_STAGE1)].copy()
    old_r["arm"] = "R_earlier"
    df = pd.concat([s2, old_r, p1[p1["arm"] == "baseline"]], ignore_index=True)

    print("=" * 78 + f"\nPhase 2, stage 2: one-word test (scoring mode: {mode})\n" + "=" * 78)
    print("\nRuns per arm:\n" + df.groupby(["arm", "lexicon_id"]).size().to_string())
    cols = ["term_object", "that_object", "wh_object", "rest_object", "object_acc",
            "term_subject", "subject_acc", "filler", "overall"]
    table = pd.DataFrame({arm: [per_seed(df, arm, c).mean() for c in cols] for arm in ["R", "T", "W", "P"]}, index=cols)
    print("\nMeans over seeds (terms and log-probabilities in nats, accuracies in %):\n" + table.round(3).to_string())

    res = {"scoring_mode": mode, "missing_runs": missing, "excluded_runs": excl}
    S = lambda arm, col: per_seed(df, arm, col)
    h1 = contrast(S("T", "term_object"), S("R", "term_object"), "less")
    h1["supported"] = bool(h1["n"] >= MIN_SEEDS[2] and h1.get("p", 1.0) < ALPHA)
    res["H1_term_T_lt_R"] = h1
    print("\nH1 (primary): the one-token term on object questions is lower with 'that' relabelled than with the real lexicon")
    show("T - R, one-token term", h1, " nats")
    print(f"  Decision rule (one-sided p < {ALPHA}, at least {MIN_SEEDS[2]} seeds): "
          f"{'SUPPORTED' if h1['supported'] else 'NOT SUPPORTED'}")
    if "ci95_t" in h1 and not h1["supported"]:
        excludes = h1["ci95_t"][0] > -INERT_MARGIN
        h1["ci_excludes_planning_effect"] = bool(excludes)
        print(f"  95% CI {'excludes' if excludes else 'includes'} -{INERT_MARGIN} nats: "
              f"{'the planned-for reduction is ruled out' if excludes else 'inconclusive'}")

    sec = {"H2_term_W_lt_R": contrast(S("W", "term_object"), S("R", "term_object"), "less"),
           "H3_term_T_lt_P": contrast(S("T", "term_object"), S("P", "term_object"), "less"),
           "H4_object_acc_T_lt_R": contrast(S("T", "object_acc"), S("R", "object_acc"), "less"),
           "H5_object_acc_W_lt_R": contrast(S("W", "object_acc"), S("R", "object_acc"), "less")}
    adj = holm({k: v["p"] for k, v in sec.items() if "p" in v})
    print("\nSecondary hypotheses (Holm-corrected across the four):")
    for k, v in sec.items():
        v["supported"] = False
        if k in adj:
            v["p_holm"] = adj[k]
            v["supported"] = bool(v["n"] >= MIN_SEEDS[2] and adj[k] < ALPHA)
        show(k, v)
        print(f"      -> {'SUPPORTED' if v['supported'] else 'not supported'}")
    res.update(sec)

    print(f"\nPlacebo check (descriptive): P - R. inert = 95% CI within +/-{INERT_MARGIN} nats; "
          f"active = CI excludes 0; otherwise inconclusive")
    desc = {}
    pr = contrast(S("P", "term_object"), S("R", "term_object"))
    pr["status"] = status3(pr)
    desc["P - R, one-token term"] = pr
    show("P - R, one-token term", pr, " nats")
    print(f"      -> placebo status: {pr['status']}")

    print("\nComponent and specificity estimates (descriptive, two-sided; prediction in brackets):")
    for label, a, b, col in [
            ("T - R, log p(that)   [lower]", "T", "R", "that_object"),
            ("T - R, log p(what)   [unchanged]", "T", "R", "wh_object"),
            ("W - R, log p(what)   [higher]", "W", "R", "wh_object"),
            ("W - R, log p(that)   [unchanged]", "W", "R", "that_object"),
            ("P - R, log p(that)   [unchanged]", "P", "R", "that_object"),
            ("P - R, log p(what)   [unchanged]", "P", "R", "wh_object"),
            ("T - R, rest of margin", "T", "R", "rest_object"),
            ("W - R, rest of margin", "W", "R", "rest_object"),
            ("T - R, subject-question term [lower]", "T", "R", "term_subject"),
            ("W - R, subject-question term [unchanged]", "W", "R", "term_subject"),
            ("W - P, one-token term", "W", "P", "term_object"),
            ("P - R, object-question accuracy", "P", "R", "object_acc"),
            ("T - R, pooled filler accuracy", "T", "R", "filler"),
            ("W - R, pooled filler accuracy", "W", "R", "filler"),
            ("P - R, pooled filler accuracy", "P", "R", "filler"),
            ("T - R, overall accuracy", "T", "R", "overall"),
            ("W - R, overall accuracy", "W", "R", "overall"),
            ("P - R, overall accuracy", "P", "R", "overall")]:
        desc[label] = contrast(S(a, col), S(b, col))
        if "[unchanged]" in label:
            desc[label]["status"] = status3(desc[label])
        show(label, desc[label])
        if "[unchanged]" in label:
            print(f"      -> {desc[label]['status']}")
    print(f"\nReproducibility (descriptive): new R runs against the earlier real-lexicon runs "
          f"({source_arm}) on seeds 2101-2108:")
    for col in ["term_object", "object_acc", "filler", "overall"]:
        label = f"R - earlier ({source_arm}), {col}"
        desc[label] = contrast(S("R", col), S("R_earlier", col))
        show(label, desc[label])
    res["descriptive"] = desc

    ph = sorted(c for c in df.columns if c.startswith("ph_"))
    full = pd.DataFrame({arm: [per_seed(df, arm, c).mean() for c in ph] for arm in ["R", "T", "W", "P", "baseline"]},
                        index=[c[3:] for c in ph])
    print("\nAll phenomena, mean accuracy (%), descriptive (baseline: seeds 2101-2108 only):\n" + full.round(1).to_string())
    return res, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--results-dir", default=str(ROOT / "results" / "phase2"))
    ap.add_argument("--phase1-dir", default=str(ROOT / "results" / "phase1_direct"))
    ap.add_argument("--allow-incomplete", action="store_true")
    a = ap.parse_args()
    out_dir = Path(a.results_dir)
    p2 = load_phase2(out_dir)
    p1 = load_phase1(a.phase1_dir, out_dir / "phase1_one_token")
    if p1.empty:
        raise SystemExit(f"no Phase 1A comparator runs found in {a.phase1_dir}")
    res, df = (stage1 if a.stage == 1 else stage2)(p2, p1, out_dir, a.allow_incomplete, read_excluded(out_dir))
    out = out_dir / f"analysis_stage{a.stage}.json"
    out.write_text(json.dumps(clean(res), indent=2, allow_nan=False))
    df.drop(columns=[c for c in df.columns if c.startswith("ph_")]).to_csv(
        out_dir / f"analysis_stage{a.stage}.per_run.csv", index=False)
    print(f"\nWrote {out} and the per-run CSV.")


if __name__ == "__main__":
    main()
