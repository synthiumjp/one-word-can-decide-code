r"""Step 1b of phase 4: does the phase-3 dependency measure (I_rest) rise over training?
Decision rule in exposure/PLAN_step1b.md. Reads results/exposure/probe_trajectory/*.json,
writes results/exposure/probe_trajectory_summary.json.

Usage:  python exposure/analyze_probe_checkpoints.py
"""
import json, re
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
TRAJ = ROOT / "results" / "exposure" / "probe_trajectory"
PAT = re.compile(r"^50pct_baseline_seed_(\d+)__step(\d+)\.json$")
MEASURES = ["I_rest", "interaction", "I_filler", "rest_share_positive"]
EXTRA = ["that_det", "that_comp", "that_rel", "zorro_object_accuracy", "zorro_subject_accuracy"]


def ci(d):
    d = np.asarray(d, float); n = len(d); m = d.mean()
    se = d.std(ddof=1) / np.sqrt(n); h = stats.t.ppf(.975, n - 1) * se
    return {"n": n, "mean": float(m), "ci95": [float(m - h), float(m + h)]}


def main():
    data = defaultdict(dict)   # seed -> step -> record
    for f in TRAJ.glob("*.json"):
        m = PAT.match(f.name)
        if m:
            data[int(m.group(1))][int(m.group(2))] = json.load(open(f, encoding="utf-8"))
    seeds = sorted(data); steps = sorted({s for d in data.values() for s in d})
    if len(seeds) != 8 or any(len(data[s]) != 8 for s in seeds):
        raise SystemExit(f"incomplete grid: { {s: sorted(data[s]) for s in seeds} }")

    # Validation: step 50000 must reproduce the existing probe.json of the run
    for s in seeds:
        ref = json.load(open(ROOT / "results" / "phase1_direct" / f"50pct_baseline_seed_{s}" / "probe.json"))["factorial"]
        diff = abs(data[s][50000]["factorial"]["I_rest"] - ref["I_rest"])
        if diff > 1e-4:
            raise SystemExit(f"seed {s}: checkpoint-50000 I_rest differs from probe.json by {diff}")

    val = lambda s, st, k: data[s][st]["factorial"][k] if k in data[s][st]["factorial"] else data[s][st][k]
    out = {"seeds": seeds, "steps": steps, "validation": "checkpoint-50000 reproduces probe.json for all seeds",
           "trajectory_mean": {k: {st: float(np.mean([val(s, st, k) for s in seeds])) for st in steps} for k in MEASURES + EXTRA},
           "contrasts": {}}
    for k in MEASURES + EXTRA:
        for lo in (1000, 10000):
            out["contrasts"][f"{k}|50k-{lo // 1000}k"] = ci([val(s, 50000, k) - val(s, lo, k) for s in seeds])
    p, sec = out["contrasts"]["I_rest|50k-10k"], out["contrasts"]["I_rest|50k-1k"]
    out["verdict"] = ("1: I_rest rises from 10k to 50k steps; usable as a positive control" if p["ci95"][0] > 0 else
                      "2: I_rest rises only from 1k; not inert but saturates early; nulls between trained models stay "
                      "uninterpretable; build a better probe" if sec["ci95"][0] > 0 else
                      "3: I_rest does not rise over training; the measure is insensitive; replace it before step 4")
    json.dump(out, open(ROOT / "results" / "exposure" / "probe_trajectory_summary.json", "w"), indent=2)
    print("mean by step: " + " ".join(f"{st // 1000}k" for st in steps))
    for k in MEASURES + EXTRA:
        print(f"  {k:24s} " + " ".join(f"{out['trajectory_mean'][k][st]:+.3f}" for st in steps))
    for k, v in out["contrasts"].items():
        print(f"{k:36s} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    print("VERDICT", out["verdict"])


if __name__ == "__main__":
    main()
