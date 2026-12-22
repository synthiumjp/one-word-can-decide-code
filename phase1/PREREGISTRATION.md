# Phase 1A pre-registration

**Confirmatory replication: is the filler-gap benefit of a grammar auxiliary loss specific to linguistic content, and what carries it?**

Status: registered on OSF under the original project (OSF link withheld for review)
before the first registered run was launched. Everything under `phase1/`,
`scripts/train_constrained.py` and the lexicon files are frozen at the commit
named in the OSF registration.

## 1. Background

The confirmatory hypotheses of the original study (CDL @ ACL 2026) were
falsified. Its main reported finding came from an exploratory random-grammar
control: a PCFG auxiliary loss with the real lexicon raised filler-gap accuracy
above the same loss with a permuted lexicon. That finding has not been tested
prospectively. This registration tests it on new seeds with the original code
and settings, then asks what carries the effect.

Exploratory estimates this study tries to confirm (lambda = 0.5, 5 seeds,
3 lexicon permutations; recomputed with `analyze_phase1.py --legacy`). Baselines
here are trained on the same data fraction as the grammar runs.

| Contrast | Outcome | 50% data | 25% data |
|---|---|---|---|
| real vs random grammar | filler | +8.8 pp | +12.9 pp |
| real vs baseline | filler | +15.7 pp | +9.1 pp |
| real vs baseline | subject-verb agreement | -1.8 pp | -0.7 pp |
| real vs baseline | determiner-noun agreement | -6.8 pp | |
| real vs random grammar | subject-verb agreement | -0.1 pp | |
| real vs random grammar | determiner-noun agreement | +0.6 pp | |

## 2. What is run

The code, run logs and checkpoints of the original study are the reference for
this section. Where the published paper's description differs (number of layers
and heads, the category inventory, how the lexicon was built), this section
states what was and will be run.

- **Model.** RoBERTa-style masked language model: 4 layers, 4 attention heads,
  hidden size 256, feed-forward size 2,048, 7,417,410 parameters.
- **Tokenizer.** The original 8,002-token BPE tokenizer, trained on the full
  corpus and used by every run in the original study at every data fraction
  (`phase1/tokenizer/tokenizer.json`, md5 `c204eec1890da2004c382ddc0d90997c`).
  Every run here uses it.
- **Data.** AO-CHILDES. The 50% (447,000 sentences) and 25% subsample files are
  the same files the original study used.
- **Training.** 50,000 steps at 50% data and 25,000 at 25%, batch size 32, all
  other settings as in the original grids. The final checkpoint is evaluated.
  No model selection on validation loss.
- **Grammar.** A hand-written PCFG in Chomsky normal form: 16 rules, 17
  nonterminals, 12 terminal categories (Det, N, V, Pro, Name, Adj, Adv, Aux, P,
  Comp, Wh, UNK). It has no gap or trace rule; clauses introduced by a
  complementiser or wh-word are `CP -> Comp S` and `CP -> Wh S`.
- **Lexicon.** 7,230 word types, each assigned one category from the majority
  spaCy part-of-speech tag of its occurrences in the corpus, with manual
  corrections. Alternate categories are not used in training.
- **Auxiliary loss.** Computed every 4 steps on 25% of the batch, over at most
  12 positions, with weight lambda = 0.5. It is the negative log inside
  probability of the model's predicted category distributions under the PCFG,
  where a fixed token-to-category matrix maps predicted token probabilities to
  categories.
- **Evaluation.** Zorro, 23 paradigms of 2,000 minimal pairs. Outcomes are the
  pooled accuracy over the paradigms of a phenomenon:
  - *filler*: `filler-gap-wh_question_object`, `filler-gap-wh_question_subject`
  - *subject-verb agreement*: `across_prepositional_phrase`,
    `across_relative_clause`, `in_question_with_aux`, `in_simple_question`
  - *determiner-noun agreement*: `across_1_adjective`, `between_neighbors`

## 3. Design

Seeds 2101-2108. None was used in the original study.

**Stage 1** (50% data; 8 seeds x 5 arms = 40 runs)

- Baseline (masked language modelling only)
- Real grammar
- Random grammar, with each of the three existing word-level permuted lexicons
  (permutation seeds 99, 2026, 31415)

**Stage 2** (run only if H1 is supported; 72 runs)

- *Role-permuted grammar*, 50% data. The real lexicon with category labels
  permuted at the level of whole classes (three permutations, seeds 4101-4103).
  Every word class stays intact, but the grammar gives it another class's
  syntactic role. The random-grammar arm instead shuffles categories across
  individual words and so destroys the classes themselves.
- *Category-only loss*, 50% data. Same lexicon, weight, schedule and position
  window as the real-grammar arm, with the inside algorithm replaced by a
  per-position target: the predicted category distribution should put its mass
  on the category of the token actually present. No grammar rule is involved
  (`train_constrained.py --aux-mode category`).
- *Second data cell*, 25% data: baseline, real grammar and the three random
  lexicons, as in stage 1.

No hyperparameter is tuned in this phase. Baseline tuning and initialisation
checks belong to Phase 2, where a net-benefit claim against the baseline is
made. H1 compares two arms that share every hyperparameter.

## 4. Hypotheses

The unit of analysis is the training seed. Where an arm has several lexicon
permutations, a seed's score is the mean over them. All contrasts are paired by
seed.

**Primary**

- **H1.** At 50% data, filler accuracy is higher with the real grammar than with
  the random grammar. Paired t-test, one-sided, alpha = .05.

**Secondary, stage 1** (Holm-corrected as one family of five)

- **H2a.** The real grammar lowers accuracy relative to the baseline on
  (i) subject-verb agreement and (ii) determiner-noun agreement. One-sided.
- **H2b.** On each of those two outcomes, real and random grammar are equivalent
  within +/-3 pp. Paired TOST.
- **H3.** Filler accuracy is higher with the real grammar than with the baseline.
  One-sided.

**Stage 2** (Holm-corrected as one family of three)

- **H4.** Filler accuracy is higher with the real grammar than with the
  category-only loss. One-sided.
- **H5.** Filler accuracy is higher with the real grammar than with the
  role-permuted grammar. One-sided.
- **H6.** At 25% data, filler accuracy is higher with the real grammar than with
  the random grammar. One-sided.

A paired TOST within +/-3 pp is reported for each stage 2 contrast. Exact
Wilcoxon signed-rank p-values, bootstrap confidence intervals over seeds,
per-seed tables and all thirteen phenomenon means are reported as robustness and
description. They do not change any decision below.

## 5. Decision rules

- **No interim analysis.** Stage 1 is analysed once, after all 40 runs have
  finished or been declared failed under section 7. Stage 2 likewise.
- H1 is supported if one-sided p < .05. If the 95% interval lies wholly below
  the original +8.8 pp, the result is reported as replicated but attenuated.
- **Stop rule.** If H1 is not supported, the programme stops. The outcome is
  written up as a failed replication of the exploratory finding. No stage 2,
  Phase 1B or Phase 2 runs are made.
- **Stage 2 is conditional.** Its runs are launched only after stage 1 is
  complete and H1 is supported. Stage 1 results are fixed before stage 2 starts.
- Reading of H4: supported means the grammar adds something that category
  supervision does not. Not supported with equivalence shown (TOST p < .05)
  means category supervision alone accounts for the filler-gap gain, and the
  effect should not be described as structural. Otherwise inconclusive.
- Reading of H5: supported means the syntactic roles the rules assign matter,
  not only which words are grouped together.
- Reading of H6: supported means the effect is not confined to one data scale.
- H2a and H2b together test the claim that the agreement cost comes from the
  auxiliary loss as such and not from linguistic content. That claim is retained
  only if, for at least one agreement outcome, both hold after correction.

## 6. Sample size

Seed-level differences in the exploratory data had SD 3.4 pp for H1 (50% data)
and 2.6 pp for H6 (25% data). With 8 seeds, simulated power for a one-sided
paired test at alpha = .05:

| True difference | SD 3.4 pp | SD 5.0 pp | SD 8.0 pp |
|---|---|---|---|
| 4.5 pp (half the 50% estimate) | .96 | .74 | |
| 6.0 pp | >.99 | .92 | |
| 6.5 pp (half the 25% estimate) | | | .67 |
| 9.0 pp | >.99 | >.99 | .89 |

## 7. Exclusions and missing data

- A run is excluded only if training or evaluation fails to complete. A failed
  run is re-launched once with the same configuration. If it fails again it is
  recorded as missing.
- A seed enters a contrast only if it has a completed run in both arms. For an
  arm with several permutations, a seed is used if at least one completed; the
  number per seed is reported.
- A hypothesis is tested only if at least 6 of the 8 seeds are available for it.
  With fewer, it is reported as untested.
- No run is excluded on the basis of its accuracy.

## 8. Work done before registration

- All analyses of the original 180 runs (170 reported plus 10 data-matched
  baselines), from which the estimates in section 1 come.
- Two smoke runs of 1,000 steps at 50% data with seed 7, one with the real
  grammar and one with the category-only loss, to confirm the code runs on the
  training machine. No Zorro evaluation was run on them.
- A dry run of the grid script, which executes no training.

## 9. Deviations

Any departure from this document is reported in a table in the write-up, with
the date, the reason and its likely effect. A change that affects a hypothesis
test is made before the affected runs are analysed, or the test is reported as
exploratory.

## 10. Known limitations

- Same architecture, corpus, benchmark and data subsamples as the original. This
  establishes reliability across training seeds, not generality across data
  samples, models or languages.
- The prior is a hand-written grammar plus a lexicon derived from a supervised
  tagger. It is not induced, and it carries annotated linguistic knowledge.
- The grammar loss is computed on predicted distributions. The words in the
  sentence fix only the number of positions scored. No arm except the
  category-only arm is told the category of the token that is present.
- The grammar cannot represent a filler-gap dependency as such. Any filler-gap
  benefit is indirect.
- Subject-verb agreement is close to chance in these cells (about 54% at the 50%
  baseline), which limits how far it can fall. Determiner-noun agreement is
  included for that reason.
- The category-only loss is summed over positions and averaged over sentences so
  that its scale is close to a sentence log-probability, but the two losses are
  not on an identical scale at a given weight. H4 compares them at the same
  nominal weight only.
- `train_constrained.py` gained one opt-in flag for the category-only arm. With
  the flag absent, 200 CPU steps on a test corpus gave losses identical to the
  unmodified script at every logged step.

## 11. What follows (not part of this registration)

- **Phase 1B**: conceptual replication with an autoregressive model on the
  BabyLM 10M-word corpus, with a non-syntactic evaluation. Registered separately,
  after 1A and before any 1B run.
- **Phase 2**: gated or annealed loss, and combination with a locality
  constraint, against a tuned baseline with two initialisation schemes.
- Checkpoints from stage 1 are kept so that training dynamics can be examined.
  Any such analysis is exploratory.
