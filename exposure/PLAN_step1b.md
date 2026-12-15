# Phase 4, step 1b: probe sensitivity over training (addendum to PLAN.md)

Written 1 Dec 2026 after step 1 was analysed and before any checkpoint below was scored. Exploratory.
PLAN.md is unchanged; this file adds a step and is logged as an addition, not a change.

## Why
Step 1 (25% vs 50% data, paired by seed) found no reliable rise in the baseline's I_rest:
50% - 25% = -0.04 [-0.31, +0.24] nats, n = 8, while I_filler rose (+0.34). By PLAN.md's rule the
measure is not shown to be sensitive. That comparison confounds data and steps (25% runs stop at 25k
steps) and compares two already-trained models. A cheaper and stronger test: does I_rest rise over
training within the same run? The authors approved this check on 1 Dec 2026.

## What
- Models: the 8 Study 1 baseline runs at 50% data (seeds 2101-2108), saved checkpoints at steps
  1000, 2000, 5000, 10000, 20000, 30000, 40000, 50000 (64 models). Read-only.
- Script: `exposure/probe_checkpoints.py` (the phase-3 probe's factorial and that-frames on the frozen
  `phase3_probe/items.json`, the same scoring code), plus Zorro filler-gap object and subject accuracy per checkpoint.
  Output: `results/exposure/probe_trajectory/<run>__step<N>.json`.
- Runner: `exposure/run_probe_checkpoints.ps1`. Analysis: `exposure/analyze_probe_checkpoints.py`.
- Validation: checkpoint-50000 is byte-identical to final_model (checked for seed 2101), so its factorial
  must reproduce the run's existing probe.json (|diff| < 1e-4 nats in I_rest); otherwise the analysis stops.

## Decision rule (fixed before scoring)
Paired over the 8 seeds, t-based 95% CI:
1. Primary: I_rest(50k) - I_rest(10k). Lower bound > 0 -> the measure tracks learning in the trained-model
   regime; usable as a positive control for the nudge study.
2. Else, secondary: I_rest(50k) - I_rest(1k). Lower bound > 0 -> the measure is not inert but saturates early;
   it does not detect late learning, so nulls between trained models stay uninterpretable; build a better probe.
3. Else: the measure is insensitive; replace it before step 4.
Also reported, not part of the rule: the same contrasts for the interaction and I_filler, the full trajectory,
and Zorro filler-gap accuracy by step (context: whether filler-gap behaviour itself is still changing after 10k).
