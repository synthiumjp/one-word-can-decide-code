r"""Pilot dose reading for followup/PLAN_A.md section 4.

Blindness: reads ONLY exposure_tokens.npz (token log-probs) and best_val_loss of the pilot runs; never
zorro_eval.json, margins or accuracies. Uses nudge/pilot_doses.py's position code (critical 'that' positions
in zorro/filler-gap-wh_question_object, either member of a pair).

Output: results/followup/A_pilot/pilot_doses_A.json, with
  * delta log p(that) of each R-down run vs R_none and each T-up run vs T_none (same positions),
  * best validation loss of every pilot run,
  * the interpolated dose (log-linear in |lambda|) hitting the target -1.21 (R-down) / +1.21 (T-up).
Usage: py -3.12 followup/pilot_doses_A.py
"""
import importlib.util, json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("pilot_doses", ROOT / "nudge" / "pilot_doses.py")
pd = importlib.util.module_from_spec(spec); spec.loader.exec_module(pd)
PIL = ROOT / "results/followup/A_pilot"
TARGET = 1.21
KEY = ("a_zorro_obj", "that")


def delta(run, ref):
    z, r = pd.load(PIL / run), pd.load(PIL / ref)
    for s in ["good", "bad"]:
        assert (z[s][0] == r[s][0]).all() and (z[s][2] == r[s][2]).all(), "token layout differs"
    pos = pd.positions(z)[KEY]
    return float((pd.lps(z, pos) - pd.lps(r, pos)).mean()), int(len(pd.lps(z, pos)))


def val(run):
    f = PIL / run / "training_log.json"
    return json.load(open(f)).get("best_val_loss") if f.exists() else None


def interp(points, target):
    """points: list of (lam, delta); log-linear in |lam|; returns lam whose delta is nearest target."""
    pts = sorted(points, key=lambda p: abs(p[0]))
    for (l0, d0), (l1, d1) in zip(pts, pts[1:]):
        if (d0 - target) * (d1 - target) <= 0 and d0 != d1:
            x0, x1 = math.log(abs(l0)), math.log(abs(l1))
            x = x0 + (target - d0) * (x1 - x0) / (d1 - d0)
            return math.copysign(math.exp(x), l0), "interpolated"
    best = min(pts, key=lambda p: abs(p[1] - target))
    return best[0], "nearest piloted (target outside range)"


def main():
    out = {"val_loss": {}, "Rdown": {}, "Tup": {}}
    for d in sorted(PIL.iterdir()):
        if d.is_dir():
            out["val_loss"][d.name] = val(d.name)
    for lam in (-0.25, -0.5, -1):
        name = f"Rdown_m{abs(lam):g}_seed_9001"
        if (PIL / name / "exposure_tokens.npz").exists():
            out["Rdown"][lam] = dict(zip(("delta", "n_pos"), delta(name, "R_none_seed_9001")))
    for lam in (0.001, 0.002, 0.004):
        name = f"Tup_{lam:g}_seed_9001"
        if (PIL / name / "exposure_tokens.npz").exists():
            out["Tup"][lam] = dict(zip(("delta", "n_pos"), delta(name, "T_none_seed_9001")))
    # stability rule (PLAN_A section 4): best validation loss at most 2% above the matching unnudged pilot run
    def stable(name, ref):
        v, r = out["val_loss"].get(name), out["val_loss"].get(ref)
        return v is not None and r is not None and v <= 1.02 * r
    for arm, ref, tgt, fmt in (("Rdown", "R_none_seed_9001", -TARGET, lambda l: f"Rdown_m{abs(l):g}_seed_9001"),
                               ("Tup", "T_none_seed_9001", TARGET, lambda l: f"Tup_{l:g}_seed_9001")):
        for l, v in out[arm].items():
            v["stable"] = stable(fmt(l), ref)
        ok = [(l, v["delta"]) for l, v in out[arm].items() if v["stable"]]
        if ok:
            lam, how = interp(ok, tgt)
            out[f"chosen_{arm}"] = {"lambda": lam, "how": how, "n_stable_doses": len(ok),
                                    "warning": None if how == "interpolated" else "target outside the stable piloted range"}
        else:
            out[f"chosen_{arm}"] = {"lambda": None, "warning": "no stable dose"}
    out["T_vs_R_unnudged_delta"] = delta("T_none_seed_9001", "R_none_seed_9001")[0] \
        if (PIL / "T_none_seed_9001" / "exposure_tokens.npz").exists() else None
    (PIL / "pilot_doses_A.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
