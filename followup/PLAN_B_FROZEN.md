# Pre-registration B: a lexically balanced filler-gap test, with familiar and held-out words

Status: FROZEN, 2026-12-09. Items, scoring and analysis code were committed first (commit c654573). Later changes go in `followup/DEVIATIONS.md`.

## 1. Question

The phase-4 paper shows that minimal pairs differing in one word can be passed by preferring that word. It recommends tests in which item-specific word preferences cannot help, the benchmark analogue of the novel-verb test. The design below cancels each word's preference algebraically only if the preference is the same in every sentence the word occurs in. Under masked or left-to-right scoring a word's probability also depends on its context, so immunity is an empirical property, and HB1 tests it. This study applies such a test to every model family in the paper.

It asks five things:
1. **Immunity.** Is the test, in practice, immune to word shifts? Models whose only change is a nudge to a few words should not move on it, even though the same items scored as ordinary pairs do move.
2. **Sensitivity.** In which model families is the test sensitive at all?
3. **Study 1.** Does the Study 1 grammar loss improve filler-gap knowledge as measured by this test?
4. **Published priors.** Do the published structural priors?
5. **Lexical generalisation.** Do any gains generalise from content words that appear in the benchmarks to held-out content words?

## 2. Items (`followup/make_items_B.py`, seed 20261210)

**Quadruples.** Each item is a quadruple in the filler × gap design (Wilcox et al., 2018), with an embedded-clause frame:

| Cell | Example | Grammatical |
|---|---|---|
| no filler, no gap (nn) | david figured out that the duck should use the boat . | yes |
| filler, gap (fg) | david figured out what the duck should use . | yes |
| no filler, gap (ng) | david figured out that the duck should use . | no |
| filler, no gap (fn) | david figured out what the duck should use the boat . | no |

The two grammatical sentences together contain exactly the same tokens, as a multiset, as the two ungrammatical sentences.

**Factors.**
- **Filler word:** *what* (object filler, inanimate object nouns) or *who* (animate object nouns).
- **Vocabulary:**
  - *Familiar*: names, nouns and verbs drawn from the content words of `exposure/items.json`, that is, BLiMP and Zorro.
  - *Held-out*: words that occur in the 50% AO-CHILDES training text at least 20 times and appear in no item of `exposure/items.json`.
  - **Frequency matching.** Each familiar word is paired with a held-out word of similar training frequency (|log frequency ratio| ≤ 0.35, closest pairs first, each word used once). Unpaired words are dropped, so the familiar and held-out sets have equal size and nearly equal mean log frequency within each slot. Pairs and frequencies are recorded in `followup/items_B_words.json`.

Content-word slots are:
- the name;
- the embedding verb (from a fixed list of question-embedding verbs that also take *that*-clauses: *knows, forgot, remembers, found out, figured out*);
- the subject noun;
- the auxiliary (*could, should, would, will, can, might*);
- a transitive verb (selection rule below);
- the object noun.

The embedding verbs and auxiliaries are shared by both vocabulary sets. Names, nouns and transitive verbs are split into the two sets.

**Word constraints.** The lexicon's transitivity and animacy features are unreliable, so names, animate nouns, inanimate nouns and transitive verbs come from hand-curated lists in `followup/make_items_B.py`. Every content word on them:
- is lowercase alphabetic;
- has the right category in the real lexicon (N, Name or V);
- occurs at least 20 times in the 50% training text;
- is familiar or held-out as defined above (checked by the script, not by hand);
- for transitive verbs: is followed by no word (utterance end or punctuation) in at most 10% of its training-text occurrences. This is an upper bound on use without an object, since questions that end on the verb also count. It keeps the no-filler-gap sentences ungrammatical. Verbs with common object-less uses (*pull, touch, cover, squeeze*) fail it.

After frequency matching, the pools hold 13 names, 16 animate nouns, 26 inanimate nouns and 5 verbs per vocabulary. Because the pools are this small, the words, not the 4,000 quadruples, are the sampling unit for generalisation (section 4).

**Case.** Items are lowercase, as in Zorro. BLiMP capitalises names and sentence-initial words, so for cased tokenizers the familiar names are familiar only in their Zorro form. All four cells of a quadruple share the same first word, so case does not affect the balanced comparison.

The word lists are frozen in `followup/items_B_words.json`.

**Counts.** 1,000 quadruples per filler × vocabulary cell, so 4,000 quadruples or 16,000 sentences. Written to `followup/items_B.json`.

The same items are also written as 8,000 ordinary pairs (`followup/items_B_pairs.json`; pair *nogap* = nn vs fn, pair *gap* = fg vs ng), so the existing scorers can be reused.

**Checks:**
- word multisets balance within every quadruple (`make_items_B.py`, always);
- token multisets balance within every quadruple under every tokenizer used (`make_items_B.py --check-tokenizer DIR ...`, run before scoring each family);
- no duplicate quadruples;
- vocabulary sets are disjoint for names, nouns and transitive verbs.

## 3. Scoring

**Sentence score.** Summed token log-probability, as in the paper:
- masked models: pseudo-log-likelihood;
- causal models: log p(token | BOS + left context), with each family's BOS as in the audit and generality runs.

**Primary per-item measure.** Balanced accuracy: the share of quadruples with S(nn) + S(fg) > S(ng) + S(fn).

**Secondary per-item measures, on the same items:**
- **Unbalanced accuracy:** the mean of pair accuracies "nn > fn" and "fg > ng". These are ordinary minimal pairs whose critical words are *that* vs *what/who*.
- **Interaction:** the mean licensing interaction I = [S(fg) − S(fn)] − [S(ng) − S(nn)], in nats. This equals the balanced margin S(nn) + S(fg) − S(ng) − S(fn), so it is the primary measure in nats rather than a separate test.

**Model sets** (all scored once, with the same code):

| Set | Models | Source |
|---|---|---|
| N | Nudge study: baseline seeds 2101–2120; *that*/N at all doses; *that*/V; placebo; two-sided; benchmark-tuned | `results/nudge/grid/*/final_model` |
| S1 | Study 1, 50% data, legacy training: baseline, real, shuffled (3 lexicons), role-permuted, category-only; seeds 2101–2108 | `results/phase1_direct/` |
| S2 | Study 1 intervention, corrected training: R, T, W, P, seeds 2101–2120; plus Plan A's R↓ and T↑ once trained | `results/phase2/`, `results/followup/` |
| C | Causal nudge study: GPT-2 baselines and arms, 4 seeds each | `results/nudge/causal/` |
| P | Published: Momen M1–M4; Yang Y1 (Dyck) and Y2 (tree-planted); fleeting memory 10M (9 seed pairs); Pythia-160M pre-pretraining family (PP1–PP7, 3 seeds) | Hub, at the commits recorded in each run's `meta.json` |
| K | Sensitivity checkpoints: nudge baseline seeds 2109–2120 at steps 10k, 20k, 30k, 40k and 50k | `results/nudge/grid/baseline_seed_21*/checkpoint-*` |

**Fleeting-memory BOS.** For the fleeting-memory models the primary scoring uses the planned BOS (id 0), and the "." context (id 14) is reported alongside, as in D9.

**Checkpoint subset.** Only the models above are scored. Set K's checkpoints exist only for seeds 2109–2120.

**Code.** Local masked runs: `followup/score_B.py` (the scoring of `exposure/score_pairs.py`; before writing, it rescores 200 Zorro object items and requires agreement with the run's own exposure scores to 0.001 nats). All other models: `exposure/external/score_external.py`, with the model directory, revision, BOS, loader and tokenizer recorded in each model's earlier audit or generality `meta.json`. Driver: `followup/run_score_B.py`. Analysis: `followup/analyze_B.py`, whose docstring lists the choices the plan leaves open (b1–b5).

## 4. Hypotheses and tests

All averages pool the four filler × vocabulary cells equally unless stated.

**HB1: immunity (validates the test).**
- **Test.** The balanced-accuracy change against same-seed baselines lies within ±2 points (paired TOST, α .05), in each of three nudge arms:
  - benchmark-tuned (*that*↑ *what*↓ in any context; 8 seeds);
  - *that*/V at the top dose (8 seeds);
  - *that*/N at the top dose (20 seeds).
- **Manipulation check.** In the benchmark-tuned arm, the unbalanced accuracy changes in the predicted direction by at least 3 points:
  - the "nn > fn" pair rises;
  - the "fg > ng" pair falls;
  - this is two one-sided t-tests against 0 (α .05 each), and both mean changes must be at least 3 points in size.

  If the manipulation check fails, HB1 is reported as untested. The test cannot show immunity to a shift that does not reach its items.
- **Equivalence** requires both the paired seed TOST at α .05 and a word-level 90% interval within ±2 (section 4, uncertainty).
- **Reading.** Supported means the test is, in practice, immune to the word shifts that move the benchmark.
- **Power.** The power of the seed TOST is checked by simulation on the 20 baseline runs before any nudge arm is scored, and reported whatever it shows (`followup/analyze_B.py --power`).

**HB2: sensitivity gate (decides which families can be interpreted).** A family's test is *sensitive* if both hold:
- (a) its baseline models' mean balanced accuracy exceeds 50%, with the 95% CI over seeds excluding 50 (for families with fewer than 3 seeds, the Wilson CI over quadruples). The gate asks whether these items register the construction, so word-level uncertainty is reported but not used here;
- (b) for set K only, balanced accuracy at step 50k exceeds step 10k (paired t over 12 seeds, one-sided α .05).

The masked BabyBERTa family is judged by (a) and (b); other families by (a) only. A family whose test is not sensitive has its method-versus-baseline results reported as uninformative, whatever they show.

**HB3: Study 1 (confirmatory if set S1/S2 passes HB2).** Balanced-accuracy differences, paired by seed:
- (i) real − baseline, legacy training, 8 seeds;
- (ii) real − shuffled (mean of the 3 shuffled lexicons per seed), legacy training, 8 seeds;
- (iii) R − T, corrected training, 20 seeds.

For each: the two-sided t-test against 0, the 95% interval (union of the seed and word intervals) and equivalence within ±2 points as defined in HB1.

Readings:
- If the Study 1 gain is word-driven, all three are equivalent to 0, while (iii) on the unbalanced measure is positive.
- A positive balanced difference with its CI excluding 0 would be evidence that the grammar loss improved the dependency itself.

**HB4: published priors (descriptive, with stated readings).** For each published comparison, report the balanced-accuracy gain with its 95% interval (uncertainty, below).

Readings, for families that pass HB2:
- interval above 0: a gain on this construction that was not produced by word preferences, to the extent HB1 supports immunity;
- interval below 0: a loss on this construction;
- interval within ±2 points: no gain on this construction;
- otherwise: inconclusive (the interval includes 0 and extends beyond ±2).

For families that fail HB2: uninformative.

**Uncertainty (all contrasts).** Two sources are reported:
- **Seeds:** a t interval over seed pairs, where there are at least 3.
- **Words:** content words are treated as a sampled factor. The variance of a mean over quadruples is estimated by the crossed-design moment method in `followup/analyze_B.py` (`word_var`): one term per word pool (names, animate nouns, inanimate nouns, verbs, each per vocabulary), minus the item noise those terms count more than once, with a t interval on Satterthwaite degrees of freedom. Embedding verbs and auxiliaries are a fixed frame.

The interval used for readings is the union of the two, or the word interval alone where there are fewer than 3 seed pairs. Before freezing, the word interval was checked by simulation on the real item layout. With word effects of SD 0–0.6 and item noise of SD 1, nominal 95% intervals covered 93–99% of replicates, for means and for familiar − held-out differences. A product-weight crossed bootstrap was tried first and rejected: it counted item noise many times over, giving intervals about five times too wide.

**HB5: lexical generalisation (descriptive, with stated readings).** For every contrast in HB3 and HB4, report the gain separately for familiar and held-out vocabulary, with the difference.

Readings:
- A gain present for familiar but not held-out vocabulary, with the difference's interval (seed and word, union) excluding 0, suggests learning tied to the benchmarks' words.
- By design, familiar words are not more frequent in training than held-out ones. The frequency ratio between the sets is reported.
- With 5 verbs per vocabulary, a familiar − held-out difference can be driven by one or two verbs. Per-verb gains are reported descriptively.

## 5. What this cannot show

- **A null in a family that fails HB2 means nothing.** This is why the gate comes first.
- **The test covers one construction**, the embedded wh-complement. It is not a general measure of structural knowledge.
- **The masked-model filler × gap probe used earlier was not shown to be sensitive** (`HANDOVER_phase4_results.md`, section 5.1). HB2 decides whether this version, with balanced accuracy over 4,000 items, does better.

## 6. Procedure and stopping

1. Commit the item generator, word lists, items, scoring and analysis scripts. Then freeze this plan.
2. Run the HB1 power simulation on the 20 baselines and record it in `followup/DEVIATIONS.md`, before scoring any other model.
3. Score all model sets. The analysis is run once, after every set is scored, including Plan A's new arms.
4. Scoring failures are rerun. Models that fail to load are reported and excluded. The analysis lists every expected model that is missing, per contrast.
5. Every deviation is logged.
