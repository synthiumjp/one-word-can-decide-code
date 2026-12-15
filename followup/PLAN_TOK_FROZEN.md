# Pre-registration: Study 2's word nudge under a second tokenizer (TOK)

Frozen in a timestamped commit before any TOK training run. The only model trained before freezing is a 200-step
pipeline smoke test (seed 9001, excluded). It confirmed that the nudge finds *that* as a single WordPiece token and
that training, Zorro evaluation and exposure scoring run, and copies of its outputs were used to test
`followup/analyze_TOK.py` (`--mock`). That test also recomputed Study 2's BPE values with the new code and reproduced
them (delta_obs 1.93 nats at +0.003; good-side mean +6.78 points).

## 1. Question
Study 2 showed, with one BPE tokenizer, that a grammar-free loss shifting log p(*that*) moves accuracy on the
paradigms *that* decides by the amount the shift predicts, with the sign set by the side *that* is on, and does not
move order-only paradigms. Does this hold when the model uses a different subword tokenizer?

## 2. The second tokenizer (`followup/make_tokenizer_TOK.py` -> `followup/tokenizer_TOK/`)
- **WordPiece**, vocabulary 8,000, trained on the full AO-CHILDES corpus (the corpus the BPE tokenizer was trained
  on), with the same Whitespace pre-tokenizer, no normaliser, the same special tokens at the same ids and the same
  [CLS] ... [SEP] template. Only the subword algorithm differs (BPE merges -> WordPiece with a "##" continuation
  prefix); the vocabulary size, and so the model's size, is unchanged.
- **Checks** (`followup/tokenizer_TOK/checks.json`, before any model): *that*, *what*, *who* and *it* are single
  tokens; all pairs of the 17 order-only paradigms remain token-identical; *that* is a critical token in every pair
  of the 9 *that*-paradigms. Segmentation differs from BPE for 50% of the item word types (17% of item word tokens)
  and for 69% of item sentences, but for only 1.4% of corpus word tokens: the two tokenizers agree on most
  child-directed words and differ mainly on benchmark vocabulary.
- **Unigram was considered first and rejected before any model was trained.** With this pre-tokenizer, the Unigram
  trainer split 136 of the corpus's 500 most frequent words (*it*, *to*, *is*, ...) into pieces, against 31 for BPE
  and WordPiece (all 31 contractions). A tokenizer that splits *it* would be an implausible test case.

## 3. Training and scoring
Identical to Study 2 (nudge/PREREGISTRATION.md section 3; nudge/run_grid.ps1) except `--baseline-tokenizer
followup/tokenizer_TOK`: `nudge/train_nudge.py`, 50% AO-CHILDES, 50,000 steps, batch 32, unlikelihood form for the
negative dose. Each run is scored with `scripts/evaluate_zorro.py` and `exposure/score_pairs.py` on the frozen
`exposure/items.json`, using the model's own tokenizer. Runner: `followup/run_TOK.ps1`.

## 4. Design
| Arm | Spec | Seeds | Runs |
|---|---|---|---|
| Baseline | none | 2101-2108 | 8 |
| *that* raised after nouns | that:0.003:N | 2101-2108 | 8 |
| *that* lowered after nouns | that:-0.5:N | 2101-2108 | 8 |

24 runs. The doses are Study 2's top positive and negative doses; there is no pilot. The shift prediction uses each
run's measured shift, so the tests do not require the doses to have the same effect as under BPE.

## 5. Definitions
As in Study 2 (nudge/PREREGISTRATION.md section 6): the 9 *that*-paradigms and their sides (7 with *that* on the
grammatical side, 2 on the ungrammatical side) and the 17 order-only paradigms from
`results/exposure/paradigm_index.csv`; delta_obs(p), the paired change in mean log p(*that*) at *that*'s critical
positions; predicted(p), the inference-time shift applied to the same-seed baseline's own margins. Raw
(summed log-probability) scores only. All quantities are computed by `followup/analyze_TOK.py`, which imports
Study 2's helpers (`nudge/analyze_grid.py`) unchanged.

## 6. Hypotheses and tests (8 paired seeds)
- **HW1 (primary): calibration.** Over 2 doses x 9 *that*-paradigms (18 cells, each the mean over 8 seeds), regress
  actual change on predicted change. Supported if the slope's 95% seed-bootstrap CI (10,000 resamples) lies within
  [0.5, 1.5] and excludes 0, and the unfitted R² against the identity line is at least 0.5.
- **HW2: signed specificity.** At +0.003, the mean change over the 7 good-side paradigms is > 0 and over the 2
  bad-side paradigms is < 0; at -0.5 both signs reverse. Four one-sided paired t-tests, Holm-corrected; supported
  if all four reject.
- **HW3: order-only paradigms do not move.** At +0.003, the mean change over the 17 order-only paradigms lies
  within ±2 points (paired TOST, α = .05).
- **Under-dosing.** A dose whose mean delta_obs on Zorro object items is below 0.5 nats in absolute value is
  reported as under-dosed; its HW2 tests are reported but not counted, and the readings below are not applied to it.

**Readings, fixed now.**

| HW1 | HW2 | HW3 | Reading |
|---|---|---|---|
| yes | yes | yes | The mechanism replicates under a second tokenizer: shifting one word's probability moves accuracy by the predicted amount, with the sign set by the side the word is on, and leaves order-only paradigms unchanged. |
| no | yes | yes | Direction and specificity replicate; the size of the effect is not the one the shift prediction gives under this tokenizer. The paper's cross-tokenizer claim is limited to direction and specificity. |
| any | no | any | The signed effect is not shown in the failing direction(s) under this tokenizer; each test is reported, and the paper does not claim that Study 2's specificity holds across tokenizers. |
| any | any | no | Order-only paradigms moved beyond ±2 points: under this tokenizer the nudge's effect is not confined to the paradigms that differ in the word. |

**Descriptive (not tested):** achieved delta_obs per dose and paradigm; per-dose Zorro object change, actual and
predicted; overall Zorro and BLiMP accuracy by arm; baseline accuracies; and, for comparison, the same quantities
for Study 2's BPE runs at the same seeds and doses, recomputed with the same code.

## 7. Power
From Study 2 (BPE, 8 seeds at these doses): the four signed means were +6.8, −4.5, −8.7 and +5.4 points with Holm
p ≤ .001; the order-only seed SD was 0.5 points, so with 8 seeds the TOST's 90% CI half-width is about 0.35 points
against a ±2 margin; the calibration slope's CI was 1.04 to 1.11 over 45 cells. If WordPiece behaves like BPE, all
three tests have power near 1. They have less if the doses act more weakly under WordPiece, which the under-dosing
rule and the descriptive comparison expose.

## 8. Execution, deviations and stopping
- One look: nothing reads an accuracy until all 24 runs are scored; `followup/analyze_TOK.py` refuses to run on an
  incomplete set and is run once.
- The 24 runs' outputs are committed before the analysis is run.
- A crashed run is rerun from scratch with the same seed and logged in `followup/DEVIATIONS.md` (TOK1, ...); the
  partial run is set aside unopened.
- Every other deviation is logged there too.
