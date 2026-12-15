r"""Confirmatory grid of the nudge study (nudge/PREREGISTRATION.md section 5) -> nudge/grid_manifest.csv.

The doses below are filled in from the pilot when the pre-registration is frozen; the script refuses to write a
manifest while any is None.  Run order is seed-major (every arm's seed s before any arm's next seed), so a
partially finished grid is balanced across arms.  Each row is one run of nudge/train_nudge.py; nudge/run_grid.ps1
trains, evaluates and scores the rows in order.

Usage:  python nudge/make_grid.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---- filled in at freezing (pilot, results/nudge/pilot/pilot_doses.json) -----------------------------------------
POS = [0.0003, 0.00045, 0.001, 0.003]   # 4 positive that/N lambdas, ascending; POS[-1] is the "top" / "highest positive" dose
NEG = -0.5                       # negative that/N lambda (unlikelihood loss)
WH = -0.5                        # lambda_wh for what/who in the two-sided arm (unlikelihood loss)
BT_NEG = -0.5                    # lambda for the negative words of the benchmark-tuned arm (unlikelihood loss)
# -----------------------------------------------------------------------------------------------------------------

SEEDS = list(range(2101, 2109))
NEW_SEEDS = list(range(2109, 2121))
BT_WORDS = [("even", -1), ("only", +1), ("ever", -1), ("that", +1), ("what", -1)]   # benchmark_tuned_words.json


def fmt(x):
    return f"{x:g}"


def main():
    if any(v is None for v in POS + [NEG, WH, BT_NEG]):
        raise SystemExit("doses not filled in yet (POS, NEG, WH, BT_NEG)")
    top = POS[-1]
    rows = []

    def add(arm, seed, spec):
        rows.append({"arm": arm, "seed": seed, "spec": spec or "", "run": f"{arm}_seed_{seed}"})

    for s in SEEDS:
        for l in POS + [NEG]:
            add(f"that_N_lambda_{fmt(l)}", s, f"that:{fmt(l)}:N")
        add("placebo_it_N", s, f"it:{fmt(top)}:N")
        add("wrongctx_that_V", s, f"that:{fmt(top)}:V")
        add("twosided", s, f"that:{fmt(top)}:N,what:{fmt(WH)}:N,who:{fmt(WH)}:N")
        add("benchtuned_ANY", s, ",".join(f"{w}:{fmt(top if sg > 0 else BT_NEG)}:ANY" for w, sg in BT_WORDS))
    for s in NEW_SEEDS:
        add("baseline", s, None)
        add(f"that_N_lambda_{fmt(top)}", s, f"that:{fmt(top)}:N")
    assert len(rows) == 96, len(rows)
    assert len({r["run"] for r in rows}) == 96
    out = ROOT / "nudge" / "grid_manifest.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{out}: {len(rows)} runs")


if __name__ == "__main__":
    main()
