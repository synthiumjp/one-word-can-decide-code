r"""
Analyse the exploratory probes (phase3_probe/PLAN.md). Reads every probe.json
under results/phase1_direct and results/phase2, maps each run to its arm, and
prints the estimates fixed in PLAN.md. Every estimate is a two-sided paired
t-test over seeds with a t-based 95% interval; the shuffled score of a seed is
the mean of its three permutations. Nothing here is confirmatory.

Usage:
    python phase3_probe/analyze_probe.py [--out results/phase3_probe/analysis.json]
"""
import argparse, hashlib, json, re, sys
from pathlib import Path
from statistics import mean, stdev
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = [
    ("phase1_direct", re.compile(r"^50pct_baseline_seed_(\d+)$"), "baseline"),
    ("phase1_direct", re.compile(r"^50pct_real_lambda_0\.5_seed_(\d+)$"), "real_legacy"),
    ("phase1_direct", re.compile(r"^50pct_random_lex\d+_lambda_0\.5_seed_(\d+)$"), "shuffled_legacy"),
    ("phase1_direct", re.compile(r"^50pct_roleperm_lex\d+_lambda_0\.5_seed_(\d+)$"), "roleperm_legacy"),
    ("phase1_direct", re.compile(r"^50pct_category_only_lambda_0\.5_seed_(\d+)$"), "category_only"),
    ("phase2", re.compile(r"^50pct_real_fixed_seed_(\d+)$"), "real_corrected"),
    ("phase2", re.compile(r"^50pct_random_fixed_lex\d+_seed_(\d+)$"), "shuffled_corrected"),
    ("phase2", re.compile(r"^50pct_R_real_correct_seed_(\d+)$"), "R"),
    ("phase2", re.compile(r"^50pct_T_that_comp_correct_seed_(\d+)$"), "T"),
    ("phase2", re.compile(r"^50pct_W_what_pro_correct_seed_(\d+)$"), "W"),
    ("phase2", re.compile(r"^50pct_P_it_comp_correct_seed_(\d+)$"), "P"),
]
MEASURES = ["interaction", "I_filler", "I_rest", "interaction_share_positive", "rest_share_positive",
            "filler_main", "that_det", "that_comp", "that_rel"]
EXPECTED = {"baseline": (8, 1), "real_legacy": (8, 1), "shuffled_legacy": (8, 3), "roleperm_legacy": (8, 3),
            "category_only": (8, 1), "real_corrected": (8, 1), "shuffled_corrected": (8, 3),
            "R": (20, 1), "T": (20, 1), "W": (20, 1), "P": (20, 1)}       # arm -> (seeds, runs per seed)


def load(items_path):
    sha = hashlib.sha256(items_path.read_bytes()).hexdigest()
    data, problems = {}, []
    for sub in ("phase1_direct", "phase2"):
        for d in sorted((ROOT / "results" / sub).glob("50pct_*")):
            hits = [(pat.match(d.name), arm) for s2, pat, arm in PATTERNS if s2 == sub and pat.match(d.name)]
            if not hits:
                print(f"  (ignored, matches no arm: {sub}/{d.name})")
                continue
            m, arm = hits[0]
            f = d / "probe.json"
            if not f.exists():
                problems.append(f"missing probe.json: {d.name}"); continue
            p = json.loads(f.read_text(encoding="utf-8"))
            if p.get("items_sha256") != sha:
                problems.append(f"scored with different items: {d.name}"); continue
            flat = {**p["factorial"], **{k: p[k] for k in ("that_det", "that_comp", "that_rel")}}
            data.setdefault(arm, {}).setdefault(int(m[1]), []).append(flat)
    for arm, (n_seeds, per_seed) in EXPECTED.items():
        seeds = data.get(arm, {})
        if len(seeds) != n_seeds or any(len(v) != per_seed for v in seeds.values()):
            problems.append(f"{arm}: expected {n_seeds} seeds x {per_seed} runs, found "
                            f"{len(seeds)} seeds, runs per seed {sorted(set(len(v) for v in seeds.values()))}")
    return data, problems


def seed_values(data, arm, measure):
    return {s: mean(r[measure] for r in runs) for s, runs in data.get(arm, {}).items()}


def paired(data, a, b, measure, fn=None):
    va, vb = seed_values(data, a, measure), seed_values(data, b, measure)
    seeds = sorted(set(va) & set(vb))
    return summarise([(fn(va[s], vb[s]) if fn else va[s] - vb[s]) for s in seeds])


def summarise(d):
    if len(d) < 3:
        return {"n": len(d), "note": "too few paired seeds"}
    m, sd, n = mean(d), stdev(d), len(d)
    se = sd / n ** 0.5
    t = m / se if se > 0 else float("nan")
    if se == 0:
        return {"n": n, "mean": m, "sd": sd, "note": "zero variance"}
    q = stats.t.ppf(0.975, n - 1)
    return {"n": n, "mean": m, "sd": sd, "t": t, "p_two_sided": 2 * stats.t.sf(abs(t), n - 1),
            "ci95": [m - q * se, m + q * se], "dz": m / sd if sd > 0 else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "phase3_probe" / "analysis.json")
    ap.add_argument("--items", type=Path, default=Path(__file__).resolve().parent / "items.json")
    a = ap.parse_args()
    data, problems = load(a.items)
    if problems:
        print("Cannot analyse yet:"); [print("  " + p) for p in problems]
        sys.exit(1)
    print("Models with probe.json per arm:", {k: sum(len(v) for v in s.values()) for k, s in data.items()})
    means = {arm: {m: mean(seed_values(data, arm, m).values()) for m in MEASURES} for arm in data}
    print("\nArm means (interaction and filler_main in nats; that_* = mean log p('that')):")
    for arm, ms in means.items():
        print(f"  {arm:20s} " + "  ".join(f"{m}={v:.3f}" for m, v in ms.items()))
    est = {
        "E1 T - R, interaction": paired(data, "T", "R", "interaction"),
        "E1r T - R, I_rest": paired(data, "T", "R", "I_rest"),
        "E2r real - shuffled, I_rest, corrected": paired(data, "real_corrected", "shuffled_corrected", "I_rest"),
        "E3r real - shuffled, I_rest, legacy": paired(data, "real_legacy", "shuffled_legacy", "I_rest"),
        "E3r real - baseline, I_rest, legacy": paired(data, "real_legacy", "baseline", "I_rest"),
        "E2 real - shuffled, interaction, corrected": paired(data, "real_corrected", "shuffled_corrected", "interaction"),
        "E3a real - shuffled, interaction, legacy": paired(data, "real_legacy", "shuffled_legacy", "interaction"),
        "E3b real - baseline, interaction, legacy": paired(data, "real_legacy", "baseline", "interaction"),
        "E4 T - R, log p(that), det frame": paired(data, "T", "R", "that_det"),
        "E4 T - R, log p(that), comp frame": paired(data, "T", "R", "that_comp"),
        "E4 T - R, log p(that), rel frame": paired(data, "T", "R", "that_rel"),
        "E5 T - R, filler main effect": paired(data, "T", "R", "filler_main"),
        "E6 P - R, interaction": paired(data, "P", "R", "interaction"),
        "E6 W - R, interaction": paired(data, "W", "R", "interaction"),
    }
    # E7: is the T - R drop in log p('that') larger in the relative-clause frame than in the determiner frame?
    t_rel, r_rel = seed_values(data, "T", "that_rel"), seed_values(data, "R", "that_rel")
    t_det, r_det = seed_values(data, "T", "that_det"), seed_values(data, "R", "that_det")
    seeds = sorted(set(t_rel) & set(r_rel) & set(t_det) & set(r_det))
    d = [(t_rel[s] - r_rel[s]) - (t_det[s] - r_det[s]) for s in seeds]
    est["E7 (T-R)rel - (T-R)det, log p(that)"] = summarise(d)
    print("\nEstimates (two-sided, paired by seed, t-based 95% CI):")
    for k, v in est.items():
        if "ci95" in v:
            print(f"  {k:48s} {v['mean']:+.3f}  [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  "
                  f"t({v['n']-1}) = {v['t']:.2f}  p = {v['p_two_sided']:.4g}  dz = {v['dz']:.2f}  n = {v['n']}")
        else:
            print(f"  {k:48s} {v}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"arm_means": means, "estimates": est}, indent=1), encoding="utf-8")
    print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()
