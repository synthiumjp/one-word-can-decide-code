# Deviations from AUDIT_PLAN.md (88f2c2e)

Written 3 Dec 2026, after all external models were scored and validated against the papers, and before
`analyze_audit.py --external` was run on any external pair. Only overall/per-paradigm accuracies of each model on
its own (validation) were looked at; no P-vs-B exchange, frequency or rest-scored measure has been computed.

## D1. Y2 has 2 seeds, not 3
`xiulinyang/TPT_10Mf_0` has a byte-identical `model.safetensors` to `TPT_10Mf_128` (same sha256, same training log
with seed=128 and output_dir experiments/128). Y2 therefore uses seeds 96 and 128 only (linear_only_{96,128} vs
TPT_10Mf_{96,128}); `TPT_10Mf_0` and `linear_only_0` are not used. For Y2, A2's CI is over paradigms (section 5
allows CIs over seeds only "where there are 3"). Y1 keeps its 3 seeds.

## D2. Validation of the Yang models
Only per-paradigm Zorro numbers are published (xiulinyang/posh-bench CSVs); BLiMP is shown only in a figure. Under
the paper's metric (minicons, no BOS, first token unscored, mean surprisal) Zorro macro is within about 1 point of
published for all 12 models, so none is excluded. Our audit scoring (summed log p with BOS) gives TPT Zorro about
5 points above published; this is the explained scoring difference (BOS context), not an exclusion. The paper
evaluates its best checkpoint; we scored the released final weights. BLiMP for the linear models is near chance
(.51-.54); this is reported, not corrected.

## D3. Mita et al. excluded (secondary set)
All five candidates (baseline, shuff_dyck, mp_struct, universal_v5, universal_v5_p1; seed 0, the only seed
released) score BLiMP 6-7 points below the paper's 3-seed means, and no scoring variant tried (mean, eos scored, no
BOS, lowercase) closes the gap. Under section 2 they are excluded and listed with this reason. Their scores stay in
results/exposure/external/mita_* and are not analysed.

## D4. Positive control replaced
Renduchintala & Bhatia (2026), `kowndinya-renduchintala/fineweb-*-100M-99-1-gpt2-124M-v0`, fails validation: on its
own targeted paradigm the targeted model is 20-40 points off the paper's Table 2 on several paradigms (e.g.
only_npi_scope 26.5 vs 69.4), and the 1% checkpoint identity cannot be confirmed (the paper gives inconsistent
sizes for the 1% mix). It is excluded. Independently of validation, the control as specified could not have done
its job: each targeted model moves one paradigm, so its overall gain falls below section 5's 1-point threshold
("no gain"), and several of the targeted paradigms are not critical-token paradigms.

Replacement, fixed now: the nudge study's benchmark-tuned demo arm (word list committed in a470fc3) against the
nudge baselines, and the that/N top-dose arm against the baselines, both analysed with the same `analyze_pair` code
once trained. These are word shifts by construction. Until they exist, the classification of the primary pairs is
reported as provisional (control pending). The R&B scores stay in results/exposure/external/rb_* and are not
analysed.

## D5. Scoring environment
The causal models were scored on CPU in a Linux venv (torch 2.15 cpu) because Windows torch was too slow on CPU;
the GPU was in use by the nudge pilot. Masked models (Momen) were scored as in 9b22f67.

## D4 implementation (7 Dec 2026, written before any grid outcome was looked at)
`analyze_audit.py --positive-control` -> results/exposure/external/positive_control/. Two pairs, both with the
phase1 tokenizer and the in-house unigram table: `PC_benchtuned_vs_baseline` (benchtuned_ANY, seeds 2101-2108, vs the
Study 1 baselines 2101-2108) and `PC_that_N_top_vs_baseline` (that/N lambda 0.003, seeds 2101-2120, vs the 20 baselines:
2101-2108 Study 1 + 2109-2120 grid). Pairs are matched by seed. The control passes if either pair comes out "word-shift"
under section 5; both are reported.

## D6. POST HOC: the "structural" label is not specific; calibration against null comparisons (8 Dec 2026)
Written after the audit, the nudge grid, and an independent review (which ran analyze_pair on in-house null
comparisons) had been seen. Nothing in the section-5 rule is changed; its labels are reported as pre-registered, and
this section adds how to read them.

Finding. analyze_pair labels comparisons with no structural prior as "structural" (exposure/external/
calibrate_audit.py -> results/exposure/external/calibration/calibration.json):
- N1 later vs earlier checkpoint of the same baseline: step 50k vs 10k is "structural" in 4 of 8 seeds at n = 1.
- N2 in-house seed vs seed: of 380 ordered pairs at n = 1, 14 "structural", 73 "mixed", 9 "word-shift"; the
  structural criterion holds in 58%. At n = 2 (200 random groupings): 1 "structural".
- N3 Yang within-family seed vs seed (causal, n = 1, 16 pairs): 2 "structural"; seed-to-seed gain SD 3.4 points,
  max 6.6.
The structural criterion (D4 >= 2 or rest >= raw) is met by general improvement (more training) and by seed noise.
"Structural" therefore means "gain present, not word-shift-like", not evidence of structure.

What survives for M1 and Y2. Their gain, D4 and rest-scored gain each exceed every null comparison of the matching
seed count (M1 vs N2 n = 1: max gain 3.9, D4 5.4, rest 2.8; Y2 vs N2 n = 2 and N3: max gain 6.6). So the gains are
larger than seed noise and are not word-shift-like under A1-A3; whether they are structural is not decided by this
screen. M1's in-house null may understate seed noise for a different architecture and corpus.

Reporting. The labels "structural" for M1 and Y2 are withdrawn in the paper's text and replaced by "not word-shift;
beyond seed noise". The pre-registered labels and this calibration are both reported. A causal positive control is
added (CAUSAL_CONTROL_PLAN.md).

## D7. Causal positive control: result and reading (9 Dec 2026, after a second independent review)
Run per CAUSAL_CONTROL_PLAN.md; results/exposure/external/causal_control/causal_control.json.
- n = 4: causal_benchtuned_low "word-shift" (gain +2.12, R2crit .999), causal_benchtuned_high "word-shift" (+2.72,
  R2crit .995 rounded; .9946), causal_that_N "no gain" (+0.58). "Detects word shifts in causal LMs": passes.
- n = 1, among comparisons with gain >= 1 point: pooled 16 of 36 word-shift (44%), 1 of 36 structural; "usable at n = 1"
  fails. The plan did not say pooled or per arm; per arm is the honest presentation (the pooled 44% mixes 0%, 0% and
  100%): that_N 0/5 word-shift, 1/5 structural (its n = 1 "gains" are seed noise: true effect +0.58, null gain SD
  1.29); benchtuned_low 0/15 (all "mixed": A2 fails, A1 holds in 15/15); benchtuned_high 16/16. The reading fails either
  way. The 16 all-pairs comparisons per arm come from 4 x 4 runs and are not independent.
- A1 at n = 1 holds in 31/31 benchtuned comparisons with gain >= 1 (min R2 .93), 4/16 for that_N, and 1/12 null pairs.
  So an A1 failure at n = 1 argues against a word shift only when the gain clearly exceeds that family's seed noise.
- Range. The control's gains reach about +2.7 (n = 4) and +4.1 (n = 1 max) on a competent baseline; benchtuned_high
  costs 13% validation loss (3.64 vs 3.22). Nothing validates the screen at 5-23 point gains or on a near-chance
  baseline.

Wording that follows (supersedes the D6 wording for M1):
- Y2: gain +22.6 far exceeds every seed-noise null (max 6.6, Yang within-family); 18.5 of 22.6 points survive
  rest-scoring. "Beyond seed noise and not word-shift-like" rests on these, not on the control.
- M1 (n = 1, no Momen seeds released): gain +4.9 exceeds in-house seed noise (max 3.9) but not the Yang within-family
  null (max 6.6) or the in-house 50k-vs-10k checkpoint null (+4.8). D4 +7.23, 95% CI over its 10 order-only paradigms
  [-4.4, +18.9]; 3.25 of 4.94 points survive rest-scoring; D3 +4.5 points toward frequency, A2 missed by a CI bound of
  -0.3. M1 is reported as "exceeds in-house seed noise; not testable against its own family's seed noise; not
  word-shift-like at n = 1, which the control shows is weak evidence".
- Causal LMs, single-word arm: the that/N nudge moved log p(that) by +0.8 to +1.4 nats in the five noun-context
  that-paradigms and the four paradigms the shift model expects to move did so by about the predicted amount (+8.8,
  +6.0, +3.2, +2.5 vs 8.5, 6.1, 3.9, 3.1), but two wh_vs_that long-distance paradigms moved with no that-shift
  (+4.8, -4.0), an H2-style signed test would not pass, and shift-prediction R2 is .58 (MLM .97). The causal evidence
  for claim (1) is the benchmark-tuned arms; the single-word arm is partial support.

## D8. Generality check on outside families: result and deviations (9 Dec 2026)
Run per GENERALITY_PLAN.md (73ca2fd); analysis committed before the full run was looked at (eb89aa5) and run once;
results/exposure/external/generality/analysis/generality.json.
Deviations and notes:
- Downloads: the HF cache's symlinks failed for 30 of 151 models (WinError 1314), at random. Those were rerun with
  run_generality.py downloading to plain local folders at a pinned commit (faeadad). Scoring is unchanged, and every run
  records its Hub commit.
- FM2 (100M): scored, then excluded by the section-3 gate. Every 100M model scores 47-52% (10M baselines 73%). The 100M
  models evidently used a different tokenizer, which is not public. The plan said "run only if the gate passes"; in
  practice the models were scored first and the gate decided inclusion (choice g3).
- The FM null uses n = 5 vs 5 (10 seeds) for a comparison with n = 9, so it is wider than an n = 9 null: conservative.
Results:
- **Runs on outside families:** yes. PP, FM and ST pass the gates; every comparison passed the same-token-id check.
- **FM1 (fleeting memory, 10M, n = 9 paired seeds):**
  - Gain +1.23 pts (seed CI [+0.25, +2.22]); BLiMP +1.00 (the paper reports +1.04); Zorro +1.47.
  - Beyond seed noise: 0 of 252 null splits reach it (null max +0.95).
  - Class "mixed":
    - A1 holds (pooled R2crit .68; per seed .43, -.43, -.36, .71, .44, .44, .34, .65, .60, so only 3 of 9 reach .5);
    - A2 fails (D3 +1.6, CI [-0.4, +3.7]);
    - A3 fails (rest-scored gain +1.17 of +1.23);
    - structural criterion holds (D4 +2.87 over 10 order-only paradigms, above the family null max of 2.17, 0/252).
  - Reading: a published gain the screen reproduces, beyond seed noise and not word-shift-like (2 of 3 word-shift
    criteria fail; nearly all of it survives rest-scoring). Per D6, the D4 gain is not by itself evidence of structure.
- **PP (Pythia-160M formal-language pre-pretraining, n = 3):**
  - No comparison has a gain beyond seed noise.
  - PP1 shuffle-Dyck vs baseline -0.22 (CI [-3.7, +3.3]); PP2 its control -0.26; PP3 shuffle-Dyck vs control +0.04.
  - PP4 random numbers +1.26 "mixed", but its CI includes 0 and its per-seed gains are +2.84, +0.65, +0.30.
  - This agrees with Hu et al. 2025, whose shuffle-Dyck BLiMP gain at 160M was +0.8 within its seed SD.
  - Nothing to screen.
- **ST (12 curriculum/stacking methods vs Baseline, n = 7):**
  - Every method is below Baseline, from -1.8 to -10.8 pts, all CIs below 0.
  - Reading 4 (specificity) has no comparisons to count.
  - The ST Baseline null at n = 3 vs 3 labels 5/140 "structural" and 19/140 "mixed" with no method difference. That
    extends D6 (the label fires on null comparisons) to an outside family.

## D9. POST HOC after a third independent review: FM1 robustness, context token, ST reversed (9 Dec 2026)
Code: run_generality.py --bosdot and generality_exploratory.py (960a966, committed before running).
Output: results/exposure/external/generality/exploratory/exploratory.json, and rescored runs in
results/exposure/external/generality_bosdot/. All of this is exploratory.

**FM context token.**
- The FM training text never contains <|endoftext|> (prepare.py joins files with "\n", and the tokenizer has no newline
  token, so lines run together). The plan's context token, id 0, is therefore an untrained embedding.
- The 19 10M models were rescored with "." (id 14) as context. All accuracies rise about 3 points.

**FM1 under both context tokens (planned <|endoftext|> / ".").**

| Measure | Planned (`<\|endoftext\|>`) | "." |
|---|---|---|
| BLiMP gain | +1.00 [+0.51, +1.50] | +1.09 [+0.61, +1.58] |
| BLiMP 5-vs-5 null max (tail share) | 0.59 (0/252) | 0.79 (0/252) |
| Overall gain | +1.23 [+0.25, +2.22] | +1.01 [+0.16, +1.86] |
| Overall null max | 0.95 | 1.12 (tail 2/252) |
| Leave-one-seed-out minimum (without seed 2347) | +0.86 | +0.69 |
| Zorro gain | +1.47 [-0.22, +3.16] | +0.93 [-0.63, +2.48] |
| Rest-scored gain | +1.17 [-0.08, +2.43], tail 0.079 | +0.97 [+0.44, +1.51], tail 0.036 |
| Exchange-predicted gain (B margin with P's critical term) | +0.07 [-0.35, +0.49] | +0.14 [-0.29, +0.58] |
| R2crit | .68 | .32 |
| Class | "mixed" | "structural" |

- Mean paradigm gain by class, planned / ".": critical-token -1.49 / +1.09; order-only +2.36 / +0.64; other-lexical
  +0.63 / +0.63; symmetric/other +2.16 / +1.20.
- The paper reports +1.04, 95% CI [0.52, 1.54], 10M, with the BabyLM evaluation pipeline (arXiv 2508.05803, checked
  9 Dec). Ours is "consistent with" that figure, not a reproduction of their metric.

**FM1 wording (supersedes D8):**
- FM1's BLiMP gain (+1.0) is robust to the context token and exceeds its seed-noise null.
- The overall BLiMP+Zorro gain is about +1 and only marginally beyond seed noise; it depends on the context token and on
  one seed pair.
- Critical-word shifts do not explain it: exchanging P's critical-token terms into B predicts +0.1, CI including 0,
  under both tokens.
- The section-5 label is unstable ("mixed" to "structural") and, per X3 below, is not evidence of structure.

**X3, ST reversed (Baseline as P against each method, n = 7; gains +1.8 to +10.8).**
- 10 of 12 are labelled "structural" and 2 "mixed"; none is "word-shift". None of these differences is structural.
- So the label pattern FM1 shows (D4 >= 2, rest-scored gain about equal to the raw gain) is also what "one arm is
  simply trained better" looks like. This is the specificity test GENERALITY_PLAN reading 4 intended, and it fails.

**Other corrections to D8:**
- PP: "no detectable gain" (n = 3, CI [-3.7, +3.3]; a +0.8 effect would be invisible). These models are a third-party
  replication, not Hu et al.'s own. The Hu et al. +0.8 is from a research agent's reading of their Table 5 and has not
  been checked.
- FM2: the 100M models "presumably" used another tokenizer; this is not verified.
- ST null: the 5 "structural" and 19 "mixed" of 140 are overlapping ordered splits, largely driven by one weak
  Baseline seed (s43, 70.8% vs 72.6-74.2%). They are not 24 independent events.
- Process: the full scoring run started at 10:09:30 and analyze_generality.py was committed at 10:11:24. Per-model
  accuracies print live to score_log.txt, so "committed before any score was looked at" cannot be verified from the
  record. The code fixed in the plan does not depend on any score.
