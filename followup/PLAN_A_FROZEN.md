# Pre-registration A: holding the grammar loss fixed while moving one word's probability

Status: FROZEN (committed as `followup/PLAN_A_FROZEN.md`). That commit, mirrored on OSF, is the registration timestamp. Pilot doses are in section 4. Later changes go in `followup/DEVIATIONS.md`, not here.

## 1. Question

In Study 1 of the phase-4 paper, relabelling *that* from determiner (Det) to complementiser (Comp) in the grammar loss's lexicon removed most of the filler-gap gain:
- Zorro object-item accuracy fell from 81.2% to 66.3%, a change of −14.9 points (95% CI −17.4 to −12.4; 20 seeds).
- The critical term fell by 1.21 nats, almost entirely through log p(*that*).

The relabelling changes two things at once:
1. the grammar loss's supervision, meaning which parses the grammar rewards;
2. the model's probability for *that*.

Reviewers asked whether the accuracy change comes from (2) alone.

This study crosses the two in a 2 × 2 design, with the grammar loss always on:

| | *that* = Det (as published) | *that* = Comp (relabelled) |
|---|---|---|
| no nudge | **R** (exists, 20 seeds) | **T** (exists, 20 seeds) |
| nudge on *that* | **R↓**: log p(*that*) lowered to T's level | **T↑**: log p(*that*) raised to R's level |

If the accuracy difference between the lexicons is carried by p(*that*):
- R↓ falls to about T's accuracy;
- T↑ rises to about R's accuracy;
- each falls or rises by the amount the shift prediction gives for its measured probability change.

If the supervision matters beyond the word's probability, the arms matched on p(*that*) still differ.

## 2. Evidence so far (motivates the design; not tested again)

- Exploratory: an inference-time shift of log p(*that*) alone predicts the T − R accuracy effect. The ratio of actual to predicted change is 1.14 (95% CI 0.93 to 1.37; 20 seeds; `results/exposure/dose_response/`).
- Exploratory probes: the boost to *that* is confined to the relativiser position (T − R: −1.54 nats there, −0.08 as a determiner, −0.12 as a complementiser).
- The filler × gap probe is not shown to be sensitive in these models (`HANDOVER_phase4_results.md`, section 5.1), so it is not used here as a measure of dependency knowledge.

## 3. Training

**Script.** `followup/train_grammar_nudge.py`. It imports `scripts/train_constrained.py`, which is frozen and unmodified, and changes only the following:
- **Dataset:** the training set additionally carries, for each token, whether it is word-initial and the lexicon category of the previous word. This is the `NudgeDataset` encoding of `nudge/train_nudge.py`, which produces the same token ids as the baseline encoding.
- **Training loop:** the loop is that of `ConstrainedTrainer.train`, with one added term inside the step. It is the nudge term of `nudge/train_nudge.py`, applied on every step:
  - λ > 0: λ × mean over eligible positions of −log p(*w*);
  - λ < 0: |λ| × mean over eligible positions of −log(1 − p(*w*)), the unlikelihood form.
- **Validation batches** do not carry the context fields.
- **Precision.** The term is computed inside the trainer's AMP autocast and scaled by its GradScaler, unlike the fp32 nudge study, and it is added on grammar steps too (only the grammar term is multiplied by λ × 4). Nudge-study λ values therefore do not transfer; the pilot sets them.

Eligible positions are masked, word-initial positions whose previous word has category N. This is the that/N context of the nudge study. The categories for the nudge context always come from the real lexicon (`data/lexicon/lexicon.json`), in both arms. The grammar loss uses each arm's own lexicon.

**Settings.** Every other setting is that of `phase2/run_phase2.ps1`, stage 2:
- 50% AO-CHILDES, the `phase1/tokenizer` tokenizer, batch 32, 50,000 steps;
- grammar λ = 0.5, grammar every 4 steps, at most 12 grammar words, unary mode `correct`.

Lexicons:
- R↓ uses the real lexicon (`data/lexicon/lexicon.json`).
- T↑ uses `data/lexicon/lexicon_that_comp.json`.

**Equivalence checks.** Both must pass before freezing; their results are recorded in section 4.
- E-a: with no nudge word, the script reproduces `scripts/train_constrained.py` bit-identically over 200 steps, for both lexicons (all weights identical).
- E-b: with no nudge word, a full 50,000-step run of seed 2101 with the real lexicon reproduces the existing `results/phase2/50pct_R_real_correct_seed_2101/final_model` weights. If GPU nondeterminism prevents bit-identity, the logged Zorro accuracies must match to within 0.1 points, and the deviation is recorded.

**Seeds.** 2101–2120, paired with the existing R and T runs. That is 40 new runs, at about 80 minutes each (pilot timing).

**Scoring.** Every new run is scored exactly as the existing R and T runs were:
- `scripts/evaluate_zorro.py`;
- `exposure/score_pairs.py` on the frozen `exposure/items.json`;
- the one-token scorer of phase 2.

Checkpoint folders are deleted after scoring, keeping `best_model` and `final_model`.

## 4. Pilot (dose finding; excluded from all tests)

**Runs.** Seed 9001, 50% data, 50,000 steps, 8 runs:
- R and T with no nudge;
- R↓ at λ ∈ {−0.25, −0.5, −1} (unlikelihood);
- T↑ at λ ∈ {0.001, 0.002, 0.004}.

**What is inspected.** For each pilot run, only two quantities are looked at:
- the mean log p(*that*) at its critical positions in `zorro/filler-gap-wh_question_object`, computed by `nudge/pilot_doses.py`'s method from `exposure_tokens.npz`;
- the best validation MLM loss.

No accuracy, margin or evaluation output of a pilot run is opened.

**Targets.**
- R↓: Δ = log p(*that*)[R↓] − log p(*that*)[R] nearest to the Study 1 value of T − R, −1.21 nats.
- T↑: Δ = log p(*that*)[T↑] − log p(*that*)[T] nearest to +1.21 nats.

A dose may be interpolated log-linearly in |λ| between piloted points.

**Stability rule.** A dose is not chosen if its validation loss is more than 2% above the matching unnudged pilot run. `followup/pilot_doses_A.py` applies this rule before interpolating, and flags a target outside the piloted range; in that case the nearest stable piloted dose is used and the shortfall is recorded here.

**Pilot readings** (`results/followup/A_pilot/pilot_doses_A.json`; nothing else was opened):

| Run | λ | Δ log p(*that*) vs unnudged | best val loss |
|---|---|---|---|
| R (no nudge) | – | – | 3.1868 |
| R↓ | −0.25 | −1.199 | 3.1868 |
| R↓ | −0.5 | −1.694 | 3.1875 |
| R↓ | −1 | −2.236 | 3.1881 |
| T (no nudge) | – | – | 3.1851 |
| T↑ | 0.001 | +0.798 | 3.1863 |
| T↑ | 0.002 | +1.399 | 3.1869 |
| T↑ | 0.004 | +1.996 | 3.1852 |

All six nudged runs pass the stability rule (largest loss increase 0.04%). Both targets lie inside the piloted range. At seed 9001 the unnudged T − R difference in log p(*that*) is −0.60 nats, about half the Study 1 value; the targets remain the pre-specified ±1.21 nats.

The pilot was interrupted once by a PC restart during the R↓ λ = −0.5 run; that run was restarted from scratch with the same seed (logged in `results/followup/A_pilot/grid_log.txt`).

**Chosen doses** (log-linear interpolation, rounded to three significant figures):
- λ(R↓) = −0.254 (interpolated −0.2540, between −0.25 and −0.5)
- λ(T↑) = 0.00161 (interpolated 0.001608, between 0.001 and 0.002)

**Equivalence results.** Both pass.
- E-a (200 steps; `results/followup/A_equiv/equivalence_Ea_200steps.json`): with no nudge, the script is bit-identical to `scripts/train_constrained.py` for both lexicons (maximum absolute weight difference 0.0). A run with a nonzero nudge differs, as it should (0.00064).
- E-b (full 50,000 steps, seed 2101, real lexicon; `results/followup/A_equiv/equivalence_Eb.json`): `final_model` and `best_model` weights are identical to the existing run (maximum absolute difference 0.0), and so is Zorro overall accuracy (63.45% in both).

## 5. Measures

All measures are per run and paired by seed. Paradigm names refer to `exposure/items.json`.
- **acc_obj:** Zorro `filler-gap-wh_question_object` accuracy under the exposure scoring, in points.
- **lp:** mean log p(*that*) at *that*'s critical positions in that paradigm.
- **pred(X vs Y):** the shift prediction. It is the change in Y's acc_obj when Y's log p(*that*) at its critical positions is shifted by the seed's measured lp(X) − lp(Y), computed from Y's own margins with the method of `exposure/dose_response.py`.
- **Secondary measures:**
  - Zorro `filler-gap-wh_question_subject` accuracy;
  - mean accuracy over the 9 *that*-paradigms, signed by the side *that* is on;
  - mean accuracy over the 17 order-only paradigms;
  - overall Zorro and overall BLiMP accuracy;
  - the remainder (non-critical) part of the margin on the object items.

## 6. Hypotheses and tests (20 paired seeds; two-sided α = .05 unless stated)

**HA1: probability with the lexicon held fixed.** Two one-sided paired t-tests, Holm-corrected:
- acc_obj(R↓) − acc_obj(R) < 0;
- acc_obj(T↑) − acc_obj(T) > 0.

**HA2: calibration.** For each of R↓ vs R and T↑ vs T, compute the ratio of the mean actual change to the mean predicted change, with a 95% bootstrap CI over seeds (10,000 resamples). Supported if both CIs lie within [0.5, 1.5].

**HA3 (primary): the lexicon at matched probability.** For the two cross-lexicon pairs matched on p(*that*), T↑ vs R and R↓ vs T, compute the adjusted difference.
- The adjusted difference is actual − predicted. The prediction comes from the residual difference in lp between the two arms, using the second arm's margins.
- It removes the part of the accuracy difference that the remaining mismatch in p(*that*) accounts for.
- Each pair gets a paired TOST against ±5 points (one third of the relabelling effect).
- HA3 is supported if both pairs are equivalent.
- The raw differences and two-sided tests against 0 are reported alongside.

**Readings, fixed now.** HA1 counts as supported only if both Holm-adjusted tests are significant; HA2 only if both ratio CIs lie wholly within [0.5, 1.5] (a CI crossing an edge is not supported, whatever the point ratio); HA3 only if both TOSTs are equivalent. The full table:

| HA1 | HA3 | HA2 | Reading |
|---|---|---|---|
| yes | yes | yes | With the grammar loss held fixed, moving p(*that*) moves accuracy by the predicted amount, and once p(*that*) is matched the lexicon label makes no difference larger than 5 points. The relabelling effect in Study 1 is carried by the word's probability. |
| yes | yes | no | As above for the direction and for the matched comparison; the size of the effect of p(*that*) is not the one the shift prediction gives. The paper's claim is limited to direction and to the matched comparison; HA3's adjustment uses the prediction, so it is reported with the raw differences, and the reading rests on the raw differences if the two disagree in sign or in equivalence. |
| yes | no | either | The grammar supervision affects accuracy beyond p(*that*) in the pair(s) not equivalent; the sign gives the direction. If the two HA3 pairs disagree, both are reported and the effect of the label is described as present in that direction only. |
| no (one test significant) | any | any | Partial: p(*that*) moves accuracy in one direction only under the grammar loss. Reported per direction; no claim that the probability carries the Study 1 effect. |
| no (neither significant) | any | any | Moving p(*that*) under the grammar loss does not move accuracy. This contradicts the word-probability account of Study 1. |

If an arm's achieved lp change is less than half its target (section 4), its tests are reported as under-dosed and the readings above are not applied to that arm.

**Secondary (descriptive):**
- all secondary measures for every arm contrast;
- validation loss;
- the nudge's achieved lp change against its target.

## 7. Power

The seed-level SD of the T − R accuracy difference was about 5.4 points (20 seeds). With 20 paired seeds, the SE is about 1.2 points, and a TOST against ±5 points has power of about .98 when the true difference is 0. The prediction adds variance: with an SD of 7 the power is about .86.

HA1 expects effects of about 15 points, so its power is essentially 1.

## 8. Deviations and stopping

- Runs that crash are rerun with the same seed.
- One look: no accuracy of a new run is opened until all 40 are trained and scored.
- The analysis script, `followup/analyze_A.py`, is committed before the first confirmatory run starts.
