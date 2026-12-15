r"""Step 1 of phase 4: does the phase-3 dependency measure rise with training data?

Compares the Study 1 models trained on 25% and 50% data, paired by seed, on the
wh-licensing interaction and its parts (phase3_probe/probe.py output, probe.json).
If the rest of the interaction (I_rest) does not rise from 25% to 50% in the baseline,
the measure has not been shown able to detect a change, and a null on it cannot be
interpreted. Writes results/exposure/probe_sensitivity.json.

Usage:  python exposure/analyze_probe_25.py
"""
import json, re
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PAT = re.compile(r"^(25|50)pct_(baseline|real_lambda_0\.5|random_lex\d+_lambda_0\.5)_seed_(\d+)$")
MEASURES = ["I_rest", "interaction", "I_filler", "rest_share_positive", "interaction_share_positive"]


def ci(d):
    d = np.asarray(d, float); n = len(d)
    if n < 2:
        return {"n": n, "mean": float(d.mean()) if n else None}
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n); h = stats.t.ppf(.975, n - 1) * se
    return {"n": n, "mean": float(m), "ci95": [float(m - h), float(m + h)],
            "p_two_sided": float(2 * stats.t.sf(abs(m / se), n - 1)) if se > 0 else None}


def main():
    data = defaultdict(lambda: defaultdict(list))   # (frac, cond) -> seed -> [probe]
    for d in (ROOT / "results" / "phase1_direct").iterdir():
        m = PAT.match(d.name)
        if not m or not (d / "probe.json").exists():
            continue
        frac, cond, seed = m.group(1), m.group(2), int(m.group(3))
        cond = "baseline" if cond == "baseline" else "real" if cond.startswith("real") else "shuffled"
        data[(frac, cond)][seed].append(json.load(open(d / "probe.json"))["factorial"])
    val = lambda frac, cond, s, k: np.mean([p[k] for p in data[(frac, cond)][s]])
    out = {"counts": {f"{f}%/{c}": len(v) for (f, c), v in data.items()}, "data_effect_50_minus_25": {}, "means": {}}
    for cond in ["baseline", "real", "shuffled"]:
        seeds = sorted(set(data[("25", cond)]) & set(data[("50", cond)]))
        for k in MEASURES:
            out["data_effect_50_minus_25"][f"{cond}|{k}"] = ci([val("50", cond, s, k) - val("25", cond, s, k) for s in seeds])
            for frac in ["25", "50"]:
                out["means"][f"{frac}%|{cond}|{k}"] = float(np.mean([val(frac, cond, s, k) for s in data[(frac, cond)]])) if data[(frac, cond)] else None
    b = out["data_effect_50_minus_25"].get("baseline|I_rest", {})
    out["verdict"] = ("measure rises with data in the baseline (CI excludes 0): usable as a positive control"
                      if b.get("ci95") and b["ci95"][0] > 0 else
                      "no reliable rise with data in the baseline: the measure is not shown to be sensitive; fix it before relying on a null")
    (ROOT / "results" / "exposure").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "results" / "exposure" / "probe_sensitivity.json", "w"), indent=2)
    print(json.dumps(out["counts"], indent=1))
    for k, v in out["data_effect_50_minus_25"].items():
        if "ci95" in v:
            print(f"{k:40s} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] n={v['n']}")
    print(out["verdict"])


if __name__ == "__main__":
    main()
