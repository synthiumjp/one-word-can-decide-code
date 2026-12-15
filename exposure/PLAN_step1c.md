# Phase 4, step 1c: is the order-only control sensitive? (addendum to PLAN.md)

Written 2 Dec 2026, after steps 1, 1b and 2 were analysed and before any checkpoint below was scored on the
exposure items. Exploratory. PLAN.md is unchanged.

## Why
Steps 1 and 1b showed the phase-3 dependency measure (I_rest) is not sensitive in trained models. The authors agreed
(2 Dec) to replace the planned "probe is equivalent under the nudge" prediction with order-only paradigms
as the no-change control. In those paradigms both members have the same words, so a critical-token nudge
cannot move them by construction (the exchange prediction is exactly 0). A null on them means something only
if they can register change. This step checks that they do over training.

## What
- Models: the same 64 checkpoints as step 1b (8 Study 1 baselines at 50% data x steps 1k, 2k, 5k, 10k,
  20k, 30k, 40k, 50k). Read-only.
- Items: the frozen exposure/items.json (all 26,400 pairs; order-only paradigms are the 17 with class
  "order-only" in results/exposure/paradigm_index.csv: 5 Zorro, 12 BLiMP).
- Script: exposure/score_checkpoints.py (the same scoring as exposure/score_pairs.py, applied to
  checkpoint-<step>; writes results/exposure/checkpoint_scores/<run>__step<N>.csv.gz). Runner:
  exposure/run_score_checkpoints.ps1. Analysis: exposure/analyze_checkpoints.py.
- Validation: checkpoint-50000 is byte-identical to final_model, so its csv must equal the run's
  exposure_pairs.csv.gz (margins identical to 1e-4).

## Decision rule (fixed before scoring)
For each order-only paradigm, the paired-seed change in accuracy from 10k to 50k steps (n = 8, t-based 95% CI).
The order-only set is a usable no-change control if both:
(a) mean over the 17 paradigms of |paired mean change| >= 5 points (well above the planned +-2-point
    equivalence bound), and
(b) at least 9 of the 17 paradigms have a CI excluding 0.
If (a) holds but (b) fails: usable only for the paradigms that do change; the pre-registration names them.
If (a) fails: order-only accuracy does not register change in trained models either; the nudge study then
has no validated no-change control and says so.
Also reported, not part of the rule: the same for 1k -> 50k, all classes' trajectories by step (descriptive;
including the early-training critical-token pattern seen in step 1b).
