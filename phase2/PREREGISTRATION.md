# Phase 2 pre-registration: corrected scoring and a one-word test

**Status:** Final version for registration (23 November 2026). Registered on OSF under the original project (OSF link withheld for review) before the first Phase 2 run is launched. Everything under `phase2/`, `scripts/train_constrained.py`, `src/grammar/inside_outside.py` and the lexicon files is frozen at the commit named in the OSF registration; any later change is reported as a deviation (section 10).

This registration follows Phase 1A (OSF link withheld for review). It has two stages. Stage 1 asks whether the Phase 1A result survives the correction of a scoring error. Stage 2 tests, by intervention, an account of the result that was found by exploring the Phase 1A models.

## 1. Background

### 1.1 What Phase 1A established (confirmatory)

A small masked language model was trained on child-directed speech with an auxiliary loss from a hand-written grammar. On the pooled Zorro filler-gap outcome, at 50% data and with eight new seeds, the real lexicon scored 8.2 points above lexicons with shuffled categories (p = .004; bootstrap 95% CI 3.8 to 12.2 as registered, t-based 2.9 to 13.6). It also scored above role-permuted lexicons (+9.8), above a category-only loss (+8.0), and above shuffled lexicons at 25% data (+9.9). The gain over the baseline (+8.5) did not survive correction for multiple tests. All 112 runs completed and none was excluded.

### 1.2 What was found afterwards (exploratory)

None of the following was registered. Each was found by examining the 112 Phase 1A models after their registered analysis.

1. **A scoring error.** The inside algorithm applied each unary rule on each of five passes, so a unary rule with probability p contributed 5p. The effective weights were 1.0 for `NP -> Pro` and `VP -> V` and 0.5 for `NP -> Name`, where the grammar states 0.2, 0.2 and 0.1. Every arm of Phase 1A and of the original study used the same code, so comparisons between arms are valid for the loss as implemented.
2. **The effect sits largely in one token.** Each pair of the two filler-gap paradigms differs by exactly one token: *what* (object questions) or *who* (subject questions) in the ungrammatical sentence and *that* in the grammatical one. Every other token occurs in both sentences. On object questions the real-minus-shuffled difference in the log-probability margin was 1.53 nats, of which 1.20 (t-based 95% CI 0.63 to 1.77, 8 of 8 seeds) was the difference in the scores of that one token. Exchanging only that token's score between arms accounted for about 81% of the real-minus-shuffled accuracy gap.
3. **The pattern follows the lexicon's labels.** The real lexicon labels *that* a determiner (Det) and *what* a wh-word (Wh). Relative to the same-seed baseline, the real arm raised log p(*that*) in the grammatical sentences by 0.54 nats, and the three shuffled lexicons, which put *that* in other classes, lowered it by 0.22 to 0.50. The role-permuted lexicon that relabels the determiner class as pronouns (and the wh class as nouns) matched the real arm on the one-token term and nearly on accuracy (74.1% against 78.5%). The two that relabel the wh class as pronouns and as prepositions raised log p(*what*) by 0.51 and 0.50 nats. Lexicons that put *that* outside the determiner and pronoun classes scored 54 to 64% on object questions.
4. **A context-free category bias explains part of it.** Adding one fitted logit offset per category to the baseline model reproduced 28% of the real-minus-shuffled gap on object questions and about half of the real arm's gain over the baseline. Predictions for this test were fixed before it was run, and the main one (at least half of the gap) failed.
5. **The real-minus-shuffled gap is in object questions.** It was +15.6 points there and +0.8 on subject questions, where every parser arm is near ceiling.
6. **The grammar covers little of the input.** Punctuation, word pieces, adverbs and words outside the lexicon have no category. In a sample of 3,000 corpus lines none was parseable as given, and about 4% were parseable once tokens without a category were removed.

### 1.3 Questions

- **Stage 1.** Does the real-over-shuffled advantage on filler-gap items hold when the grammar's rules are scored with their stated probabilities?
- **Stage 2.** Does the one-token term on object questions depend causally on the category the lexicon gives to *that*, and on the category it gives to *what*?

## 2. What is run

Model, data, tokenizer, training settings and evaluation are those of Phase 1A, unchanged: a RoBERTa-style masked language model with 4 layers, 4 heads, hidden size 256 and 7.4M parameters; the 50% subsample of AO-CHILDES; 50,000 steps; batch size 32; the Phase 1A tokenizer (md5 `c204eec1890da2004c382ddc0d90997c`); auxiliary loss weight 0.5, computed every fourth step on a quarter of the batch over at most 12 positions; the final checkpoint; Zorro scored by `scripts/evaluate_zorro.py`.

Two things differ from Phase 1A.

**Unary scoring mode.** `--unary-mode legacy` is the Phase 1A behaviour and remains the default. `--unary-mode correct` computes the exact unary closure, so that the score of a sequence of category distributions is its log probability under the stated rule probabilities. The corrected scorer agrees with an independent plain-Python inside computation on 500 category strings, on soft inputs up to length 12 including inputs floored as in training, and on every string of length 2 to 4. In legacy mode a 60-step training run gives weights identical to the Phase 1A commit. The correction changes nothing else: tokens without a category still contribute no probability mass, and the loss still acts on the model's predicted category distributions.

**One-word lexicons.** Each is the real lexicon with the category of one word type changed and nothing else. Each changes the category of exactly one vocabulary token.

| Arm | File | Change | Role |
| --- | --- | --- | --- |
| R | `lexicon.json` | none | unmodified reference |
| T | `lexicon_that_comp.json` | *that*: Det to Comp | intervention on the grammatical member |
| W | `lexicon_what_pro.json` | *what*: Wh to Pro | intervention on the ungrammatical member |
| P | `lexicon_it_comp.json` | *it*: Pro to Comp | placebo |

Comp is the alternative category the real lexicon already records for *that*. In this lexicon the Comp class otherwise holds *and*, *but*, *or*, *plus* and *n'*, and the grammar gives Comp and Wh the same rules (`CP -> Comp S`, `CP -> Wh S`), so under T the grammar treats *that* exactly as it treats *what*. The tokenizer splits contractions (*that's* becomes *that*, *'*, *s*), so the relabelling applies to the token wherever it occurs, including inside contractions; the lexicon's separate entries for contracted forms are never looked up. *Who* is not changed in any arm.

The placebo word was chosen by a rule fixed before any Phase 2 run: among vocabulary tokens the real lexicon labels Det or Pro that do not occur in the tokenised form of any sentence of the two filler-gap paradigms, the one whose frequency is closest to that of *that*. Frequency is the number of occurrences of the vocabulary id in the full AO-CHILDES corpus tokenised with the Phase 1A tokenizer, including occurrences as a piece of a longer word. That token is *it* (108,671 occurrences against 103,862 for *that*; *what* has 95,510). The same token is selected if frequency is counted in the 50% training file or over whitespace-delimited words. Like T, the placebo moves a frequent word from a class the grammar favours into Comp.

## 3. Design

### 3.1 Stage 1: corrected scoring (32 runs)

Seeds 2101 to 2108, the Phase 1A seeds. Arms: the real lexicon and the three shuffled lexicons (ids 99, 2026, 31415), all with `--unary-mode correct`. The Phase 1A baseline, real and shuffled runs on the same seeds serve as comparators. The baseline has no auxiliary loss and is unaffected by the scoring mode.

### 3.2 Stage 2: one-word test (80 runs)

Seeds 2101 to 2120. Arms R, T, W and P on all twenty seeds. R is trained anew on every seed, including seeds 2101 to 2108, for which a real-lexicon run under the same scoring mode already exists (from stage 1 or from Phase 1A). Those earlier runs were seen before stage 2 and are not used in any stage 2 test; the new R runs are compared with them only as a check of reproducibility.

The scoring mode of stage 2 is fixed by the outcome of stage 1:

- if S1 (below) is supported, every stage 2 run uses `--unary-mode correct`;
- if S1 is not supported, every stage 2 run uses `--unary-mode legacy`.

The analysis script writes the mode to `results/phase2/stage1_decision.json`, never overwrites that file, and the runner reads the mode from it. Stage 2 is run in either case.

The reason for the rule: if the advantage holds under correct scoring, the corrected method is the one of interest and the causal test is made on it. If S1 is not supported, stage 2 examines the loss as implemented in Phase 1A, which is the loss that produced the registered result. An unsupported S1 is not taken to show that the result depended on the error (section 6).

### 3.3 Order and looks

Stage 1 is run to completion and analysed once. Stage 2 is then run to completion and analysed once. There is no interim analysis within a stage. The runner's log shows each run's overall Zorro accuracy, as in Phase 1A. Each run's evaluation file and one-token file are written to disk when the run finishes; they are not opened, and no registered outcome is computed, until the stage is complete.

## 4. Outcomes

- **Pooled filler-gap accuracy**: the Phase 1A primary outcome, accuracy over the 4,000 pairs of the two filler-gap paradigms.
- **One-token term** (object questions): over the 2,000 pairs of `filler-gap-wh_question_object`, the mean of log p(*that* | grammatical sentence with *that* masked) minus log p(*what* | ungrammatical sentence with *what* masked). Computed by `phase2/score_one_token.py` with the tokenizer and masking of the registered evaluation. The script checks that each pair differs in exactly that one token and that its paradigm accuracy equals the one in `zorro_eval.json` to within 0.002; a run that fails either check is not scored.
- **Object-question accuracy**: accuracy on that paradigm, from `zorro_eval.json`.

The one-token term is the primary outcome of stage 2 because it is the quantity the exploratory analysis identified and because its seed-level variability, relative to the effects expected, is smaller than that of accuracy (section 7).

## 5. Hypotheses and tests

The unit of analysis is the training seed. For the shuffled-lexicon arm a seed's score is the mean over the three lexicons, and a seed counts only if all three are present. All contrasts are paired by seed. Tests are paired t-tests at alpha = .05, one-sided in the stated direction. Confidence intervals are t-based 95% intervals. Bootstrap intervals and Wilcoxon signed-rank tests (exact where there are no ties) are reported alongside as robustness checks and decide nothing.

### Stage 1

- **S1.** With corrected scoring, pooled filler-gap accuracy is higher with the real lexicon than with the shuffled lexicons (n = 8).

S1 is the only test in stage 1. Reported with it, as estimates with two-sided intervals and no test: the corrected real arm against the corrected shuffled arm, the corrected-minus-legacy difference for the real arm and for the shuffled arm, and the corrected real arm against the baseline, each on pooled filler-gap accuracy, object-question accuracy, the one-token term, overall accuracy, subject-verb agreement and determiner-noun agreement.

### Stage 2

- **H1 (primary).** The one-token term is lower in T than in R (n = 20).
- **H2.** The one-token term is lower in W than in R.
- **H3.** The one-token term is lower in T than in P.
- **H4.** Object-question accuracy is lower in T than in R.
- **H5.** Object-question accuracy is lower in W than in R.

H1 is tested alone. H2 to H5 are Holm-corrected as a family of four.

The predicted directions rest on the Phase 1A pattern in section 1.2, item 3: putting *that* in the determiner or pronoun class raised its probability in these sentences, putting it elsewhere lowered it, and putting *what* in the pronoun class raised the probability of *what*. Those observations were made under legacy scoring. For corrected scoring the same directions are assumed, not established; under both modes the grammar gives far more weight to determiners and pronouns than to complementisers and wh-words (expected category shares among generated strings: Det 0.087, Pro 0.258, Comp 0.012, Wh 0.012 under legacy scoring; Det 0.186, Pro 0.151, Comp 0.005, Wh 0.005 under correct scoring; `phase2/grammar_category_shares.py`). Category share alone does not determine the effect, since nouns have the same share as determiners and lexicons that labelled *that* a noun lowered its probability.

Reported as estimates with two-sided intervals and no test, with the prediction in brackets:

- P minus R on the one-token term [unchanged], as the check on the placebo;
- T minus R on log p(*that*) [lower] and on log p(*what*) [unchanged];
- W minus R on log p(*what*) [higher] and on log p(*that*) [unchanged];
- P minus R on log p(*that*) and on log p(*what*) [unchanged];
- T minus R and W minus R on the rest of the margin;
- T minus R on the subject-question one-token term [lower, since those items also contain *that*], and W minus R on it [unchanged, since they contain *who*, not *what*];
- W minus P on the one-token term;
- T, W and P minus R on pooled filler-gap accuracy and on overall accuracy, and P minus R on object-question accuracy;
- the new R runs minus the earlier real-lexicon runs under the same scoring mode, on seeds 2101 to 2108;
- mean accuracy on every Zorro phenomenon for each arm.

Each estimate predicted to be unchanged is classified in one of three ways: *inert* if its 95% interval lies within plus or minus 0.5 nats, *active* if its interval excludes zero, and *inconclusive* otherwise. With twenty seeds the expected half-width of the interval is about 0.4 nats, so a truly inert contrast will be classified inconclusive more often than not. Inconclusive is not read as active.

All tests are one-sided and all reported intervals are two-sided, so a supported test can have an interval that includes zero.

## 6. Decision rules and interpretation

**S1.** Supported if p < .05 with at least 6 of 8 seeds complete. If supported, the Phase 1A advantage on the pooled outcome does not depend on the scoring error. If not supported, no conclusion of absence is drawn; the estimate and its interval are reported, and stage 2 proceeds with legacy scoring.

**H1.** Supported if p < .05 with at least 16 of 20 seeds complete in both arms. If supported, the one-token term depends on the category given to *that*. If H1 is not supported and the 95% interval for T minus R excludes -0.5 nats, relabelling *that* does not reduce the term by the amount the exploratory analysis implied. If H1 is not supported and the interval includes -0.5, the result is inconclusive. A difference in the direction opposite to the prediction cannot support H1 and is reported with its two-sided interval.

**H2 to H5.** Each is supported if its Holm-adjusted p < .05 with at least 16 seeds. H2: the term depends on the category of *what*. H3: the effect of relabelling *that* exceeds that of the same kind of change to a word of matched frequency. H4, H5: the dependence is large enough to appear in accuracy.

**Reading the pattern.**

- H1 and H3 supported: the term depends on the label of *that* specifically. This reading does not require the placebo to be classified inert.
- H1 supported, H3 not supported: relabelling *that* lowers the term, but the data do not show that this exceeds the effect of relabelling another frequent word. The effect is then attributed to the change of label only relative to R.
- H1 and H2 both supported, with no component predicted unchanged classified active: the term depends on the labels of both words that distinguish the pairs.
- H2 supported without H1: the term depends on the label of *what* and the account of *that* is not supported.
- H1 or H2 supported but H4 and H5 not: the dependence is shown for the token scores and not shown for accuracy. No claim of absence is made for accuracy, whose tests have lower power.
- Neither H1 nor H2 supported, with both intervals excluding -0.5: the one-word account is wrong, and the localisation found in Phase 1A has another cause.
- The placebo is classified active: single-word relabelling of this kind is not inert. T and W are then interpreted through H3 and the W-minus-P estimate, and the limitation is stated. If the placebo is inconclusive, specificity rests on H3.
- S1 supported while the corrected real arm and the corrected shuffled arm do not differ on the one-token term (reported with stage 1): the advantage under corrected scoring is then not carried by that token. Stage 2 still runs as registered, and this is reported as a limit on what it can explain.

In every case the claims concern these two paradigms and this grammar. A supported H1 does not show that the grammar has no other effect, and none of these tests bears on whether the model learns phrase structure.

## 7. Sample size and power

**Stage 1.** Eight seeds, to keep the pairing with Phase 1A. In Phase 1A the seed-level standard deviation of the real-minus-shuffled difference in pooled filler-gap accuracy was 6.4 points. Power is .95 for the Phase 1A effect (8.2 points), .77 for 6 points and .56 for 4.5 points. A failure of S1 is therefore weak evidence against an effect of half the original size, which is why no conclusion of absence is drawn from it.

**Stage 2.** Twenty seeds. In Phase 1A, the standard deviation of seed-paired differences in the one-token term between the real arm and each of the six other single-lexicon parser arms was 0.54 to 1.27 nats (median 0.84); across all 36 pairs of arms it was 0.27 to 1.27 (median 0.70). Taking 0.9, power for H1 is .77 for a true difference of 0.5 nats, .89 for 0.6 and .97 for 0.75. If the standard deviation is 1.1, power is .62 for 0.5 and .76 for 0.6. With eight seeds it would be .41 for 0.5 at a standard deviation of 0.9. The planning value of 0.5 comes from Phase 1A: the real arm raised log p(*that*) by 0.54 nats over the baseline.

For H2 and H3, at the strictest Holm threshold (alpha/4) and a standard deviation of 0.9, power is .53 for 0.5 nats, .71 for 0.6 and .89 for 0.75. For H4 and H5 the standard deviation of paired differences in object-question accuracy was 11 to 16 points between the real arm and the other parser arms; taking 12, power at alpha/4 is .31 for 5 points, .71 for 8 and .89 for 10. The accuracy tests are therefore informative only for large effects.

## 8. Exclusions and missing data

A run is excluded only if training, evaluation or one-token scoring fails to complete. A failed run is rerun once with the same seed and settings. If it fails again it is excluded: the runner does not attempt it a third time, its name is added to `results/phase2/excluded_runs.txt`, and it is reported. The analysis script accepts a name on that list only if the runner's log records two failures of that run. A run interrupted by a power or system failure is restarted from step zero with the same seed, and the restart is reported. No run is excluded on the basis of its results; the analysis script refuses an exclusion list that names a finished run. A seed enters a contrast only if every run it needs for both arms is complete. The analysis script refuses to analyse a stage while any planned run that is not on the exclusion list is unfinished.

## 9. Work done before registration

- Phase 1A: 112 runs, registered analysis completed (OSF link withheld for review).
- Exploratory analysis of the 112 Phase 1A models: per-token scoring of all filler-gap pairs and of six other paradigms; masked prediction on 20,000 held-out lines; the category-offset test. Scripts are in `phase2_explore/`.
- The corrected scorer, the three lexicons, the scoring script, the runner and the analysis script were written and tested (21 tests). The analysis script was run on synthetic results with planted effects and on the Phase 1A files alone.
- On CPU, with seed 3 and 30,000 lines: one 60-step run in each scoring mode.
- On the training machine (AMD RX 7900 GRE, Windows, Python 3.12), on 23 November 2026, before registration:
  - The package was confirmed to be byte-identical to the tested version (`git apply --check --reverse` of the distributed patch against the working tree).
  - A dry run of the runner for stage 1 (32 planned runs) and for stage 2 with `-AssumeMode correct` (80 planned runs). Both passed preflight, including the tokenizer hash and the check that each one-word lexicon differs from the real lexicon in exactly one token. Nothing was trained.
  - Two 1,000-step training runs with seed 7 and `--unary-mode correct`, one with the real lexicon and one with the T lexicon. Both completed without error. Only training and validation losses were inspected. Neither model was evaluated on Zorro or scored with `score_one_token.py`. Seed 7 is not a registered seed. The outputs are in `results/phase2_smoke/`, which no analysis script reads.
  - `phase2/score_one_token.py` was run once on an existing Phase 1A model (`50pct_real_lambda_0.5_seed_2101`), writing to `results/phase2_smoke/p1_check.json`. It reproduced that run's registered Zorro accuracy. The one-token term for this model was already known from the exploratory analysis.
  - The 21 tests in `phase2/tests/` were run and passed.
- No Phase 2 run with a registered seed has been started, and no model trained with corrected scoring or with a one-word lexicon has been evaluated.

## 10. Deviations

Any change to the frozen files, the design or the analysis after registration will be reported as a deviation, with its date and reason, in the paper and in a note on the OSF project.

## 11. Limitations

- One architecture, one corpus, one benchmark, one hand-written grammar. Nothing here addresses generality.
- The grammar covers little of the input (section 1.2, item 6). The corrected scorer computes probabilities under the stated rules; it does not make the grammar a model of child-directed speech.
- The primary outcome of stage 2 was chosen after seeing the Phase 1A models. Stage 2 is confirmatory for the new arms only.
- The object-question paradigm is template-generated. The one-token term is specific to it and to the subject-question paradigm.
- Stage 1 has eight seeds; its null would be weak.
- The placebo matches T in token frequency and in the class it moves to, but it starts in the pronoun class, not the determiner class, and *it* and *that* are not interchangeable words. It controls for relabelling a frequent, favoured word as a complementiser, not for every difference between the two words.
- W has no matched placebo. Moving a word into the pronoun class makes more category sequences parseable, the opposite of the change in T and P. W is interpreted relative to R, with the W-minus-P estimate reported.
- *That*, *what* and *it* occur in other Zorro paradigms, so differences in overall accuracy between arms are not clean measures of side effects.
- The interventions test dependence on two labels. They do not identify the mechanism by which a label changes a token's probability in context; the offset test showed that a context-free bias accounts for only part of it.
- The baseline is not tuned, and no claim of net benefit over a baseline is tested.

## 12. Compute

Stage 1: 32 runs, about 53 hours. Stage 2: 80 runs, about 133 hours. Estimates are from Phase 1A run times (about 100 minutes per run) and were not measured for the corrected scorer.
