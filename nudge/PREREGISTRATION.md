# Pre-registration: a grammar-free positional nudge reproduces critical-token gains on minimal pairs

Status: FROZEN 3 Dec 2026. The git commit that introduces this file under this name is the registration
timestamp; the file is then mirrored on OSF. Nothing in the confirmatory design had been run at freezing. From
the pilot (section 4) only the log-probabilities named there and MLM loss were inspected. Later changes are
logged in nudge/DEVIATIONS.md, not made here.

This study is one of three parts of the phase-4 paper. The others are the audit of published structural-prior
models (exposure/external/AUDIT_PLAN.md, its own plan) and the frequency-controlled score.

## 1. Question
The grammar-loss gain on Zorro filler-gap items is carried mostly by the probability of one word, *that*
(Studies 1-2; phase 4 steps 2 and 2b). Several of the paradigms involved are decided entirely by word frequency:
a unigram model scores 100% on 6 of the 9 *that*-paradigms and 0% on the other 2 it decides
(results/exposure/robustness/). Does an auxiliary loss that knows no grammar, and only raises log p(*that*)
at masked positions after a noun, reproduce the grammar-loss gain? Does it change accuracy across minimal-pair
paradigms as much as, and in the direction that, an inference-time shift of log p(*that*) predicts?

## 2. Evidence so far (exploratory; motivates the design, not tested again here)
- Relabelling *that* moves BLiMP and Zorro paradigms in the direction set by the side of the pair *that* is on.
  Paradigms with *that* on the grammatical side fall; the two with *that* on the ungrammatical side
  (`wh_vs_that_with_gap*`) rise by about 3 points. Placebo and *what*-relabelling controls are flat
  (results/exposure/cells.csv).
- An inference-time shift of log p(*that*) alone predicts the relabelling effect (ratio of actual to predicted
  1.14 [0.93, 1.37], Zorro object items, n = 20) and about 55% of the legacy real-lexicon gain over the
  baseline, with a wide CI. Exchanging both *that* and *what*/*who* scores predicts about 80%
  (results/exposure/dose_response/, results/exposure/analysis.json).
- Under a frequency-normalised (SLOR-style) score the real − baseline gain on the *that*-paradigms survives
  (+2.1 -> +3.6 points), and the critical-token exchange still predicts condition differences
  (Zorro critical-token R² 0.86 -> 0.84). The critical term correlates r = 0.89 with the unigram critical
  margin (results/exposure/robustness/summary.json).
- Order-only paradigms register training change: from 10k to 50k steps the mean |change| is 7.8 points, and
  11/17 CIs exclude 0 (exposure/PLAN_step1c.md). They serve as the no-change control. All 17 are pure
  token-multiset ties. The phase-3 dependency probe is not used; it failed two sensitivity checks.
- Category of the word before the critical *that* (lexicon majority tag): Zorro filler-gap object N 65%,
  subject N 91%; BLiMP `wh_questions_*` about 60% N; BLiMP `wh_vs_that_no_gap` and `wh_vs_that_with_gap` V.
  This gives the context contrast in H3.

## 3. Training
- Script: `nudge/train_nudge.py` (the freezing commit; nudge/run_grid.ps1 refuses to run with uncommitted changes). The multi-word extension
  for the two-sided and benchmark-tuned arms is added before freezing and must reproduce the single-word
  script bit-identically for single-word specs.
- Base training is that of the Study 1 baselines: scripts/train_babyberta.py, 50% AO-CHILDES subsample,
  phase1/tokenizer, the same hyperparameters, 50k steps.
- Equivalence: at lambda = 0, and with no nudge word, the script reproduces scripts/train_babyberta.py
  bit-identically (nudge/tests/run_equivalence.py, 200 steps, all weights identical). The 8 existing
  Study 1 baselines (seeds 2101-2108) are therefore the baseline arm for those seeds.
- Nudge loss: lambda * mean over eligible masked positions of -log p(w). A position is eligible when it is
  masked, word-initial, and the original word before it has lexicon category C. Applied on every step.
  For a multi-word spec the loss is the sum over words of each word's term with its own signed lambda.
- Negative lambda (changed 3 Dec, after the pilot run at lambda = -1 diverged): |lambda| * mean over eligible
  positions of -log(1 - p(w)) (unlikelihood loss, Welleck et al. 2020), which is bounded below by 0.
  The original form lambda * mean(-log p(w)) is unbounded below for lambda < 0 (`--negative-loss nll`).
  Positive lambda is unchanged. Equivalence re-checked on the merged code (878852f): baseline, lambda = 0,
  no nudge word and insertion rate 0 are bit-identical; the single-word flags and the one-entry spec give
  identical weights.
- Words are whitespace words, looked up whole after lowercasing. So "don't" is V and "mommy's" is Name.
  - A position is word-initial if it is the first token of its whitespace word.
  - The previous word's category comes from the original text, so it does not depend on masking.
  - Words not in the lexicon count as UNK and are never in the N or V context.
  - Known lexicon quirks are kept, because the lexicon is frozen: *that* itself is Det, and some
    interjections (e.g. "yay") are N.
  - On average about 3 positions per batch of 32 are eligible in the N context.

## 4. Pilot (dose finding; excluded from all tests)
- Part 1 (running since 2 Dec 21:38): seed 9001; baseline plus that/N at lambda in {-1, 0.25, 0.5, 1, 2, 4};
  7 runs (nudge/run_pilot.ps1, results/nudge/pilot/).
- From part 1, choose 4 positive lambdas so that the change in mean log p(*that*) at the critical positions of
  the Zorro object items (against the seed-9001 baseline) spans about +0.25 to +2 nats, with one level as near
  as possible to +0.54 (the real-lexicon value). Choose one negative lambda as near as possible to -1.2 nats
  (the *that*-relabelling value). If lambda = -1 diverges or degrades MLM loss by more than 5%, the negative
  arm uses the largest stable negative lambda found in up to 2 further pilot runs.
- Part 2 (after the multi-word extension): seed 9001; two-sided spec at the chosen top positive *that* lambda
  with *what* and *who* at lambda_wh in {-0.5, -1} (2 runs). Choose lambda_wh so that the mean change in log p
  of *what* and *who* at their critical positions in the 9 *that*-paradigms pooled is nearest the real-lexicon
  models' mean change there (*what* −0.21, *who* −0.51 nats; *who* is never critical in the Zorro object items).
  Reference values (nudge/pilot_doses.py, results/nudge/pilot/pilot_doses.json; real_legacy − baseline, 8 seeds):
  *that* +0.54 [−0.10, +1.19] nats at Zorro object critical positions, +0.38 pooled over the 9 paradigms;
  T − R *that* relabelling −1.22 [−1.40, −1.04] at Zorro object positions.
- Pilot record (3 Dec; log-probabilities and MLM loss only; change in mean log p(*that*) at Zorro object
  critical positions against the baseline, and best validation MLM loss; baseline 2.805):

  | lambda | 0.0003 | 0.001 | 0.003 | 0.01 | 0.03 | 0.1 | 0.25 | 0.5 | 1 | 2 | 4 | -1 (nll) |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | delta log p(that), nats | +0.37 | +0.94 | +1.77 | +2.68 | +3.61 | +4.11 | +4.48 | +4.71 | +4.74 | +4.74 | +4.73 | diverged |
  | val loss | 2.804 | 2.804 | 2.802 | 2.806 | 2.822 | 2.877 | 2.936 | 3.002 | 3.107 | 3.190 | 3.289 | 6.58 |

  Unlikelihood (negative) doses, *that*/N: lambda -0.5 -> -1.15 nats (val 2.807), -1 -> -1.66 (2.809),
  -10 -> -3.74 (2.813).
  Two-sided, *that* +0.003 and *what*/*who* at lambda_wh (unlikelihood), mean change over the 9 *that*-paradigms
  pooled: lambda_wh -1 -> *what* -0.61, *who* -0.64 (mean -0.63); -3 -> -1.19, -1.15 (mean -1.17);
  *that* +1.72 at Zorro object in both (val 2.807, 2.809).

  The part-1 doses all saturated (log p(*that*) near its ceiling), so the pilot was extended below them:
  lambda in {0.003, 0.01, 0.03, 0.1}, then {0.0003, 0.001}. lambda = -1 diverged (final MLM loss 159), so
  the negative loss was changed (section 3) and the negative dose is calibrated with unlikelihood runs at
  lambda in {-1, -10}, replacing the "up to 2 further pilot runs" above. Part 2's lambda_wh grid is
  re-chosen from those runs on the unlikelihood scale. A dose may be interpolated (log-linear in lambda)
  between pilot points.
- Pilot part 2 was run as: two-sided at lambda_wh in {-1, -3} and *that*/N unlikelihood at -0.5 (3 runs).
- **Chosen doses (3 Dec):**
  - Positive *that*/N: 0.0003, 0.00045, 0.001, 0.003 (expected about +0.37, +0.56, +0.94, +1.77 nats).
    0.00045 is interpolated log-linearly between 0.0003 and 0.001 for the +0.54 target; the others were piloted.
    "Highest positive lambda" / "top dose" below = 0.003.
  - Negative *that*/N: -0.5 (unlikelihood; piloted, -1.15 against the -1.22 target).
  - lambda_wh = -0.5 (unlikelihood). Both piloted values overshoot the target mean (-0.36: *what* -0.21, *who*
    -0.51). Going from -1 to -0.5 kept 0.69 of the *that* effect in the 9 paradigms pooled; the same ratio
    predicts about -0.43 for *what*/*who* at -0.5, nearer the target than -1 (-0.63). Not piloted.
  - Benchmark-tuned arm: words with sign + at 0.003, words with sign - at -0.5 (unlikelihood), context ANY.
- The chosen lambdas are written into this document, and it is then frozen. Pilot outcomes other than the
  log-probabilities named above, and MLM loss for stability, are not inspected before freezing.

## 5. Design (confirmatory unless marked)
| Arm | Spec (word: sign, context) | Doses | Seeds | New runs |
|---|---|---|---|---|
| Baseline | none | 0 | 2101-2108 (existing) + 2109-2120 (new) | 12 |
| Nudge | that: +/-, N | 0.0003, 0.00045, 0.001, 0.003, -0.5 | 2101-2108 | 40 |
| Nudge, top dose | that: +, N | 0.003 | 2109-2120 | 12 |
| Placebo | it: +, N | 0.003 | 2101-2108 | 8 |
| Wrong context | that: +, V | 0.003 | 2101-2108 | 8 |
| Two-sided (mimics the grammar loss) | that: +, N; what, who: -, N | that 0.003; what, who -0.5 | 2101-2108 | 8 |
| Benchmark-tuned demonstration (descriptive) | top-5 words, signed, ANY | + words 0.003, - words -0.5 | 2101-2108 | 8 |

Total: 96 new runs (nudge/make_grid.py -> nudge/grid_manifest.csv, run by nudge/run_grid.ps1) plus 18 pilot
runs, about 85 GPU-hours at about 52 min per run.

Benchmark-tuned arm, fixed now: the 5 critical words with the largest predicted summed accuracy gain over all
BLiMP and Zorro paradigms under an inference-time shift of +1 nat (or -1 nat, whichever is larger for that
word), computed on the 8 Study 1 baselines with the method of exposure/dose_response.py. The sign of each
word's lambda follows its better direction. It is tuned on the test items by design: it measures how far a
grammar-free, benchmark-aware loss can move the benchmark, for comparison with published structural priors.
Candidates are critical tokens that are purely alphabetic whole words of exposure/items.json (989 words).
Word list (exposure/benchmark_tuned_words.py, results/exposure/robustness/benchmark_tuned_words.json, computed
2 Dec 2026 after the rule above was committed in 88f2c2e): *even* −, *only* +, *ever* −, *that* +, *what* −.
*even* and *only* act on the same mirrored NPI-licensor pairs; the rule is kept as written. Predicted joint
inference-time gain at 1 nat: mean per-paradigm +1.4 points (BLiMP), +3.0 points (Zorro).

Dropped after the reframe (authors, 2 Dec): the context-free (that/ANY) arm and the insertion arm. They are not
needed for the headline and save 24 runs.

Every run is scored with scripts/evaluate_zorro.py and exposure/score_pairs.py on the frozen
exposure/items.json, and the same per-paradigm critical-token analysis is run as for the 184 existing models.
The frequency-controlled (SLOR-style) score of exposure/robustness_freq.py is reported alongside every result.

Deferred to a separate, later pre-registration: *only*/*ever* families; the small causal model.

## 6. Hypotheses and tests
Definitions:
- The *that*-paradigms are the 9 paradigms of class critical-token with critical word *that* in
  results/exposure/paradigm_index.csv: 2 Zorro filler-gap and 7 BLiMP wh-paradigms.
  (blimp/animate_subject_trans carries the label "that" but is class symmetric/other; it is excluded.)
- delta_obs(p) is the paired-seed change, against the same-seed baseline, in mean log p(*that*) at *that*'s
  critical positions in paradigm p.
- predicted(p) = acc_base,p(delta_obs) - acc_base,p(0), computed from the same-seed baseline's own margins by
  the inference-time shift, as in exposure/dose_response.py.
- Pairs whose two members have identical token multisets have critical term 0 and predicted change 0 by
  construction; they are kept in every accuracy.

The hypotheses:
- **H1 (primary): calibration.** Over the that/N arm's 5 doses x 9 *that*-paradigms (45 cells, each the
  mean over 8 seeds), regress actual Δacc on predicted(p).
  - Supported if the slope's 95% seed-bootstrap CI lies within [0.5, 1.5] and excludes 0, and the
    unfitted R² (against the identity line) is ≥ 0.5.
  - Why not a per-dose test on Zorro object items, as in the earlier draft: the run-to-run SD of
    actual − predicted on that paradigm is about 13-15 points (the real − baseline contrast gives a 95% CI
    of [-8, +17] points with 8 paired seeds, results/exposure/dose_response/summary.json). A ±5-point TOST
    per dose would have essentially no power at 8 or 20 seeds. Pooling across doses and paradigms in the
    slope is what makes the calibration testable. The Zorro object per-dose differences are reported
    descriptively, against ±5 points (about half the real-lexicon gain of 9.4 points).
- **H2: signed specificity.**
  - At the highest positive dose, the mean Δacc over the 7 paradigms with *that* on the grammatical side
    is > 0, and over the 2 paradigms with *that* on the ungrammatical side it is < 0.
  - At the negative dose, both signs reverse.
  - Four one-sided paired t-tests over seeds, Holm-corrected.
- **H3: context.** At the highest positive dose, (that/N − that/V) Δacc is larger for the noun-context
  paradigms (Zorro filler-gap object and subject, BLiMP `wh_questions_object_gap`, `wh_questions_subject_gap`)
  than for the verb-context paradigms (`wh_vs_that_no_gap`, and the sign-flipped `wh_vs_that_with_gap`).
  Paired t-test on the per-seed difference of the two group means.
- **H4: order-only paradigms do not move.** At the highest positive dose, with 20 seeds against 20
  baselines, the mean Δacc over the 17 order-only paradigms lies within ±2 points (paired TOST, alpha .05).
  (Averaging over 17 paradigms reduces run noise; the power of this test is checked by simulation on the
  20 baseline runs before the nudge runs are analysed, and reported whatever it shows.)
- **H5: placebo.** it/N: the mean Δacc over the 9 *that*-paradigms, signed by the side *that* is on, lies
  within ±2 points (paired TOST).
- **Secondary (descriptive, with stated expectation): share of the grammar-loss gain.**
  - At the dose whose delta_obs on Zorro object items is nearest +0.54, report nudge Δacc / (real − baseline
    Δacc) on the *that*-paradigms, using Study 1's 8 legacy real-lexicon models. Expected about 55%.
  - The same for the two-sided arm. Expected about 80%.
  - Above 70% means the nudge reproduces the gain. Below 50% means the grammar loss does more than shift
    these words.
- **Secondary (descriptive):** the benchmark-tuned arm's BLiMP and Zorro overall accuracy gain over the
  baseline, against the gains reported for published structural priors in the audit.

## 7. Deviations and stopping
- Runs that crash are rerun with the same seed.
- Every deviation is logged in nudge/DEVIATIONS.md.
- One look: no outcome analysis until the whole confirmatory grid is complete.

## 8. Decisions taken (authors, 2 Dec 2026)
1. Scope: the *that* family only; *only*/*ever* and the causal model in a later pre-registration.
2. Two-sided arm added. Benchmark-tuned demonstration arm added. Context-free and insertion arms dropped.
3. Margin: fixed before the pilot. The per-dose ±5-point Zorro object test was replaced by slope equivalence
   [0.5, 1.5] after a power check on existing data (section 6, H1).
4. Registration: protocol committed to git with its hash recorded, mirrored on OSF.
