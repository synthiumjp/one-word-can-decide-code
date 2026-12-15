# Deviations from nudge/PREREGISTRATION.md (frozen at da71661)

## Crashed / interrupted runs (section 7: rerun with the same seed)
- 5 Dec 2026: Windows rebooted at 00:30 during training of `that_N_lambda_0.001_seed_2105` (started 00:21;
  38 of 96 runs finished). No final model was written. The partial directory was moved to
  results/nudge/grid_interrupted/ and the run was restarted from scratch with the same seed by re-launching
  nudge/run_grid.ps1. No outputs of the grid were inspected.

## Analysis choices where the protocol is silent
- Listed as c1-c14 in the docstring of nudge/analyze_grid.py (committed d55baa4, before any grid outcome).

## Provenance
- run_meta.json records the repo HEAD at launch. The 38 runs before the reboot record da71661 (the freeze); the 58
  after it record d6c25d7, which added only nudge/DEVIATIONS.md and nudge/analyze_grid.py / h4_power.py (d55baa4).
  nudge/train_nudge.py, nudge/run_grid.ps1, nudge/grid_manifest.csv, exposure/score_pairs.py and
  scripts/evaluate_zorro.py are byte-identical between da71661 and d6c25d7 (`git diff --stat` empty).
- analyze_grid.py was committed (d55baa4, 4 Dec) while about 29 grid runs had finished. Their outputs were not opened;
  this cannot be shown from the record beyond the commit order and the protocol's one-look rule.
- The audit positive-control code (e501ce7) was committed 2 s after analyze_grid.py wrote its outputs; the outputs were
  read only after that commit. Again this rests on the commit order, not on anything verifiable.

## Analysis-level deviations found after the confirmatory run (independent review, 8 Dec 2026)
- Confirmatory score. Section 6 says the SLOR-style score is "reported alongside every result"; it does not say which
  score decides. analyze_grid.py's docstring made the raw score the deciding one. This was our choice, not the
  protocol's, and it is not among c1-c14. Under raw all of H1-H5 are supported; under SLOR H5 is not (TOST p = .057).
  Both are reported, and H5 is reported as supported under raw only.
- c11 (Zorro object per-dose descriptive) tested the CI of actual dAcc against +-5 points; section 6 describes
  actual - predicted. The latter is in nudge/exploratory.py (E5): all five doses' 95% CIs lie within +-1.7 points.
- The secondary "share" results (section 6) are reported as they came out, including the bands they fall in: nearest
  dose 0.46 [-0.71, 2.87] ("below 50%"), two-sided arm 2.35 [-3.20, 13.51] (overshoot, not reproduction); both CIs
  are too wide to support either reading.

## Post hoc, exploratory (nudge/exploratory.py -> results/nudge/exploratory/; not confirmatory)
- E1: H1 with the frozen nominal pilot doses in place of delta_obs: slope 0.65, unfitted R2 0.55; with leave-one-seed-
  out delta_obs: slope 1.08, R2 0.97. With that's critical term restored to baseline, mean |dAcc| over the 45 cells is
  0.66 points against 4.21 actual. H1 is therefore read as a mediation result (the accuracy change runs through
  log p(that) at the critical positions), not as an ex-ante prediction of accuracy from the dose.
- E2/E3: the placebo it/N raises log p(that) at Zorro object critical positions by +0.66 nats (top that/N dose +1.93);
  the placebo's signed mean over the 9 that-paradigms is +0.96 points, 95% CI [0.17, 1.75], p = .023 against 0.
  The specificity claim is accordingly "accuracy tracks the change in log p(that), however induced".
- E4: the benchmark-tuned gain is concentrated in the only-NPI paradigms (+48.9, +46.4, +16.5 points); paradigm-mean
  gain +1.47 points; 7 paradigms fall by more than 1 point.
- E1 addendum (second review): the H1 slope CI [1.04, 1.11] excludes 1 (the nudge slightly over-delivers relative to
  the shift prediction), and one paradigm, blimp/wh_questions_subject_gap_long_distance, moves 0.37-0.60x its
  prediction at all five doses (exploratory.json, per_paradigm_actual_over_predicted_own); pooled R2 hides it.
