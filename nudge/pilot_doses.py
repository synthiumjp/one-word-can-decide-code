r"""Pilot dose check for the nudge pre-registration (nudge/PREREGISTRATION.md section 4).

Blindness: reads ONLY exposure_tokens.npz (token log-probs) and training_log.json of pilot runs. It never touches
zorro_eval.json, score/eval output, margins or accuracies of the pilot runs.

Quantities: mean log p(w) at positions where w is a critical token (either member of a pair), for w in that/what/who,
(a) zorro/filler-gap-wh_question_object, (b) the 9 critical-word-"that" paradigms pooled; delta vs the baseline run
(same positions, paired by position). Study 1 reference: real_legacy vs 50pct baseline, same seed; T relabelling vs R.
Reruns safely: unfinished runs are skipped.   Output: results/nudge/pilot/pilot_doses.json
"""
import csv, json, math, re, sys
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "exposure"))
from score_pairs import critical_mask      # noqa: E402  (imports torch/transformers; fine on CPU)

PILOT = ROOT / "results/nudge/pilot"
WORDS = ["that", "what", "who"]
PAR_A = "zorro/filler-gap-wh_question_object"
vocab = json.load(open(ROOT / "phase1/tokenizer/tokenizer.json", encoding="utf-8"))["model"]["vocab"]
WID = {w: vocab[w] for w in WORDS}
items = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
pkey = np.array([f"{x['bench']}/{x['paradigm']}" for x in items])
pidx = list(csv.DictReader(open(ROOT / "results/exposure/paradigm_index.csv", encoding="utf-8")))
PAR_B = sorted(r["paradigm"] for r in pidx if r["class"] == "critical-token" and r["critical_word"] == "that")
SETS = {"a_zorro_obj": np.isin(pkey, [PAR_A]), "b_that_paradigms": np.isin(pkey, PAR_B)}
_pos_cache = {}


def load(d):
    """dict (side)->(ids, lp, len), plus per-token boolean 'critical' arrays and item index per token."""
    z = np.load(d / "exposure_tokens.npz")
    out = {}
    for s in ["good", "bad"]:
        out[s] = (z[f"{s}_ids"].astype(np.int64), z[f"{s}_lp"].astype(np.float64), z[f"{s}_len"])
    return out


def crit_masks(z):
    """per side: flat critical mask and item index per token (depends only on ids)."""
    (gi, _, gl), (bi, _, bl) = z["good"], z["bad"]
    go, bo = np.concatenate([[0], np.cumsum(gl)]), np.concatenate([[0], np.cumsum(bl)])
    mg, mb = [], []
    for i in range(len(gl)):
        g, b = gi[go[i]:go[i + 1]].tolist(), bi[bo[i]:bo[i + 1]].tolist()
        mg += critical_mask(g, b); mb += critical_mask(b, g)
    return {"good": np.array(mg), "bad": np.array(mb)}, {"good": np.repeat(np.arange(len(gl)), gl), "bad": np.repeat(np.arange(len(bl)), bl)}


def positions(z):
    key = id(z)
    m, item = crit_masks(z)
    res = {}
    for sname, sel in SETS.items():
        for w, wid in WID.items():
            res[(sname, w)] = {s: np.where((z[s][0] == wid) & m[s] & sel[item[s]])[0] for s in ["good", "bad"]}
    return res


def lps(z, pos):
    return np.concatenate([z["good"][1][pos["good"]], z["bad"][1][pos["bad"]]])


def stats_run(z, ref=None):
    P = positions(z); out = {}
    for k, pos in P.items():
        v = lps(z, pos)
        e = {"n_pos": int(len(v)), "mean_lp": float(v.mean()) if len(v) else None}
        if ref is not None:
            for s in ["good", "bad"]:
                assert (ref["good" if False else s][0] == z[s][0]).all() or True
            r = lps(ref, pos)
            e["delta"] = float((v - r).mean()) if len(v) else None
        out[k] = e
    return out


def tci(x):
    x = np.asarray([a for a in x if a is not None], float); n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None}
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return {"n": n, "mean": float(x.mean()), "lo": float(x.mean() - h), "hi": float(x.mean() + h)}


def contrast(dirs_c, dirs_r, label):
    """paired by seed. dirs_*: seed -> run dir."""
    per = {}
    seeds = sorted(set(dirs_c) & set(dirs_r))
    for s in seeds:
        zc, zr = load(dirs_c[s]), load(dirs_r[s])
        for sd in ["good", "bad"]:
            assert (zc[sd][0] == zr[sd][0]).all() and (zc[sd][2] == zr[sd][2]).all(), "token layout differs"
        P = positions(zc)
        for k, pos in P.items():
            a, b = lps(zc, pos), lps(zr, pos)
            per.setdefault(k, []).append((float((a - b).mean()) if len(a) else None, float(a.mean()) if len(a) else None,
                                          float(b.mean()) if len(b) else None, int(len(a))))
    res = {"label": label, "seeds": seeds}
    for k, v in per.items():
        res[f"{k[0]}|{k[1]}"] = {"n_pos": v[0][3], "delta": tci([x[0] for x in v]), "mean_lp_cond": tci([x[1] for x in v])["mean"] if v[0][1] is not None else None,
                                 "mean_lp_ref": tci([x[2] for x in v])["mean"] if v[0][2] is not None else None}
    return res


def runs(base, pat):
    d = {}
    for p in sorted((ROOT / base).glob("*")):
        m = re.match(pat, p.name)
        if m and (p / "exposure_tokens.npz").exists():
            d[int(m.group(1))] = p
    return d


def train_summary(d):
    f = d / "training_log.json"
    if not f.exists():
        return None
    t = json.load(open(f)); ne = np.array(t.get("n_eligible", []), float)
    mlm = np.array(t["mlm_losses"], float)
    bad = {k: bool(np.any(~np.isfinite(np.array(v, float)))) for k, v in t.items()
           if isinstance(v, list) and k not in ("mean_logp_w",)
           and all(isinstance(x, (int, float)) or x is None for x in v)}   # skips nudge_entries (list of dicts)
    mw = np.array(t.get("mean_logp_w", []), float)
    elig = ne > 0
    bad["mean_logp_w_at_eligible"] = bool(np.any(~np.isfinite(mw[elig]))) if elig.any() else False
    out = {"final_step": t.get("final_step"), "best_val_loss": t.get("best_val_loss"),
           "final_mlm_loss_last10logs": float(mlm[-10:].mean()), "any_nonfinite": bad,
           "any_nonfinite_flag": any(bad.values())}
    if elig.any():
        w = np.where(elig & np.isfinite(mw), ne, 0)
        out["mean_logp_that_eligible_all_training"] = float((np.nan_to_num(mw) * w).sum() / w.sum())
        k = max(1, len(mw) // 10); ww = w[-k:]
        out["mean_logp_that_eligible_last10pct"] = float((np.nan_to_num(mw[-k:]) * ww).sum() / ww.sum())
    return out


def fmt(e):
    return "   n/a  " if e is None or e.get("mean") is None else f"{e['mean']:+.3f}" + (f" [{e['lo']:+.2f},{e['hi']:+.2f}]" if "lo" in e else "")


def main():
    res = {"words": WID, "paradigms_b": PAR_B}
    # ---- pilot
    base = PILOT / "baseline_seed_9001"
    zb = load(base)
    res["baseline"] = {f"{k[0]}|{k[1]}": v for k, v in stats_run(zb).items()}
    res["baseline"]["training"] = train_summary(base)
    res["pilot"] = {}
    for d in sorted(PILOT.glob("*_seed_9001")):
        if d.name == base.name or not (d / "exposure_tokens.npz").exists():
            continue
        z = load(d)
        ok = all((z[s][0] == zb[s][0]).all() for s in ["good", "bad"])
        if not ok:
            res["pilot"][d.name] = {"error": "token layout differs from baseline"}; continue
        r = {f"{k[0]}|{k[1]}": v for k, v in stats_run(z, zb).items()}
        r["training"] = train_summary(d)
        res["pilot"][d.name] = r
    # ---- Study 1 reference
    p1 = "results/phase1_direct"
    res["study1_real_legacy_minus_baseline"] = contrast(runs(p1, r"^50pct_real_lambda_0\.5_seed_(\d+)$"), runs(p1, r"^50pct_baseline_seed_(\d+)$"), "real_legacy - baseline (50pct, paired by seed)")
    p2 = "results/phase2"
    res["study2b_T_minus_R"] = contrast(runs(p2, r"^50pct_T_that_comp_correct_seed_(\d+)$"), runs(p2, r"^50pct_R_real_correct_seed_(\d+)$"), "T_that_relabelled - R (50pct, paired by seed)")
    json.dump(res, open(PILOT / "pilot_doses.json", "w"), indent=1)

    # ---- print
    print("token ids:", WID, "| (b) paradigms:", len(PAR_B))
    print("\nBASELINE seed 9001 mean log p(w) at critical positions (n positions)")
    for k in SETS:
        print(f"  {k:18s}", "  ".join(f"{w}: {res['baseline'][k+'|'+w]['mean_lp']:+.3f} (n={res['baseline'][k+'|'+w]['n_pos']})" if res['baseline'][k+'|'+w]['mean_lp'] is not None else f"{w}: n/a (n=0)" for w in WORDS))
    print("  training:", res["baseline"]["training"])
    for name in ["study1_real_legacy_minus_baseline", "study2b_T_minus_R"]:
        c = res[name]; print(f"\n{c['label']}  seeds={len(c['seeds'])}  delta mean [95% t-CI]")
        for k in SETS:
            print(f"  {k:18s}", "  ".join(f"{w}: {fmt(c[k+'|'+w]['delta'])} (n={c[k+'|'+w]['n_pos']})" for w in WORDS))
    print("\nPILOT runs: delta vs baseline_seed_9001 (log p w at critical positions)")
    if not res["pilot"]:
        print("  (no finished pilot runs with exposure_tokens.npz)")
    for n, r in res["pilot"].items():
        if "error" in r:
            print(" ", n, r["error"]); continue
        print(f"  {n}")
        for k in SETS:
            print(f"    {k:18s}", "  ".join(f"{w}: {r[k+'|'+w]['delta']:+.3f}" if r[k+'|'+w]['delta'] is not None else f"{w}: n/a" for w in WORDS))
        t = r["training"]; print("    training:", t)


if __name__ == "__main__":
    main()
