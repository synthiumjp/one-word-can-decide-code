# Phenomenon-level search for word-driven gains (fixed 22 Dec 2026)

Status: frozen 22 Dec 2026 on the authors' approval, by committing this file before any phenomenon-level result was computed.
Changes after this commit go in AUDIT_DEVIATIONS.md.

## 1. Why

The published-gains search (Appendix E) admitted a comparison only if its overall gain on all 26,400 pairs was at
least 1 point. The one published gain we know to be word-driven, our own grammar loss, does not pass that bar: it
is a gain on one construction. Relabelling *that* moved Zorro object filler-gap accuracy by 14.9 points but overall
Zorro accuracy by about half a point. A search based on overall gain would have missed the case the paper is built on.

Papers usually claim gains on named phenomena ("improves filler-gap dependencies", "helps NPI licensing"). One word can
decide a phenomenon far more easily than a whole benchmark. This plan repeats the diagnostic one phenomenon at a time.

Question: among public method-versus-baseline comparisons, are there gains on individual phenomena that are larger than
seed noise and carried by the probabilities of the critical words?

## 2. What has already been seen

- Overall gains, class means (Table E2) and per-paradigm results for the audited families (M1-M4, Y1, Y2) were computed
  in December 2026, and some per-paradigm numbers were read while writing Appendix E.
- Per-paradigm results of the generality families (PP, FM, ST) were computed by `generality_exploratory.py`.
- No result grouped by phenomenon has been computed for any model.

Because some per-paradigm numbers have been seen, every result in Step 1 is **exploratory**. Only comparisons first
scored in Step 2 can give a confirmatory result.

## 3. Phenomena (fixed)

A phenomenon is a group of paradigms. BLiMP and Zorro are kept separate (26 groups).

BLiMP: the `linguistics_term` field of the BLiMP data (github.com/alexwarstadt/blimp, commit 3e56b06f):
- anaphor_agreement (2): anaphor_gender_agreement, anaphor_number_agreement
- argument_structure (7): causative, drop_argument, inchoative, intransitive, passive_1, passive_2, transitive
- binding (7): principle_A_c_command, principle_A_case_1, principle_A_case_2, principle_A_domain_1, principle_A_domain_2,
  principle_A_domain_3, principle_A_reconstruction
- control_raising (5): existential_there_object_raising, existential_there_subject_raising, expletive_it_object_raising,
  tough_vs_raising_1, tough_vs_raising_2
- determiner_noun_agreement (8): determiner_noun_agreement_1, _2, _irregular_1, _irregular_2, _with_adj_2,
  _with_adj_irregular_1, _with_adj_irregular_2, _with_adjective_1
- ellipsis (2): ellipsis_n_bar_1, ellipsis_n_bar_2
- filler_gap_dependency (7): wh_questions_object_gap, wh_questions_subject_gap, wh_questions_subject_gap_long_distance,
  wh_vs_that_no_gap, wh_vs_that_no_gap_long_distance, wh_vs_that_with_gap, wh_vs_that_with_gap_long_distance
- irregular_forms (2): irregular_past_participle_adjectives, irregular_past_participle_verbs
- island_effects (8): adjunct_island, complex_NP_island, coordinate_structure_constraint_complex_left_branch,
  coordinate_structure_constraint_object_extraction, left_branch_island_echo_question,
  left_branch_island_simple_question, sentential_subject_island, wh_island
- npi_licensing (7): matrix_question_npi_licensor_present, npi_present_1, npi_present_2, only_npi_licensor_present,
  only_npi_scope, sentential_negation_npi_licensor_present, sentential_negation_npi_scope
- quantifiers (4): existential_there_quantifiers_1, existential_there_quantifiers_2, superlative_quantifiers_1,
  superlative_quantifiers_2
- s-selection (2): animate_subject_passive, animate_subject_trans
- subject_verb_agreement (6): distractor_agreement_relational_noun, distractor_agreement_relative_clause,
  irregular_plural_subject_verb_agreement_1, irregular_plural_subject_verb_agreement_2,
  regular_plural_subject_verb_agreement_1, regular_plural_subject_verb_agreement_2

Zorro: the paradigm name before its last hyphen (13 groups): agreement_determiner_noun (2), agreement_subject_verb (4),
anaphor_agreement (1), argument_structure (3), binding (1), case (1), ellipsis (1), filler-gap (2), irregular (1),
island-effects (2), local_attractor (1), npi_licensing (2), quantifiers (2).

Items are the frozen `exposure/items.json`. The phenomenon gain is the unweighted mean of its paradigms' accuracy
changes, so the 2,000-pair Zorro object paradigm counts once, like the others.

## 4. Measures, per comparison and phenomenon (all from existing scores)

For method P and baseline B, seeds matched as in the earlier plans, under the models' own shared tokenizer:
- Accuracy is the share of pairs with margin > 0, as in `analyze_audit`. Where B is several runs per seed (V1), every
  measure is averaged over them.
- **Gain:** mean over seeds of the phenomenon gain, with a t interval over seeds when there are at least 3 per side.
- **Exchange-predicted gain:** substitute P's critical terms into B's margins (the forward exchange of
  `analyze_audit.analyze_pair`) and recompute the phenomenon gain over all the group's paradigms. In token-identical
  pairs the critical term is 0, so they contribute no predicted change by construction.
- **Remainder gain:** the phenomenon gain when every pair is scored by its remainder (margin minus critical term).
- **Order-only gain:** the mean gain over the group's token-identical paradigms, where it has any. Reported, not used to classify.

## 5. Screen (fixed)

A phenomenon gain is a **candidate** if:
- (a) it is at least 2 points;
- (b) with 3 or more seeds per side, its seed interval excludes 0;
- (c) it exceeds the largest gain on the same phenomenon in the family's seed-versus-seed null. Nulls are built as in
  `analyze_generality.py` / `generality_exploratory.py`, every split in both directions: PP, the 6 ordered pairs of
  its 3 baseline seeds; FM, the 252 ordered 5-vs-5 splits of the 10 standard-attention seeds (for each context token);
  ST, the 140 ordered 3-vs-3 splits of its 7 baseline seeds; Y1, the 6 ordered pairs of linear_only_chunk_{0,96,128};
  Y2, the 6 ordered pairs of linear_only_{0,96,128}; in-house validation cases as in section 6. A family
  with no null of its own (one seed per side) is reported as **one seed, not classified**.

Each candidate is classified:
- **word-driven** if both:
  - W1: the exchange-predicted gain has the same sign as the gain and is at least half its size;
  - W2: the remainder gain is less than half the gain;
- **not word-driven** if neither holds;
- **mixed** if one holds.

The frequency test of Appendix B is not used: most phenomena have too few frequency-decided paradigms. A two-paradigm
group whose gain sits in one paradigm is classified as it stands, and the per-paradigm values are reported beside it.

## 6. Validation (run first, read before Step 1)

The screen must recover gains known to be word-driven:
- V1 (the motivating case): Study 1, published lexicon against the mean of the three shuffled lexicons (original
  implementation, 8 seeds, `results/phase1_direct`), Zorro filler-gap. Null: the 70 ordered 4-vs-4 splits of the 8
  baseline seeds of the same runs (`results/phase1_direct/50pct_baseline`).
- V2: Study 2, *that* raised after nouns at λ = 0.003 against baseline (20 seeds: `results/nudge/grid`, with the
  baselines of seeds 2101-2108 taken from `results/phase1_direct`, as in Study 2). Deciding phenomenon: Zorro filler-gap,
  where *that* is in the grammatical sentence of both paradigms. BLiMP filler_gap_dependency is reported but does not
  decide, because it mixes paradigms where *that* is grammatical with ones where it is not. Null: 1,000 random 10-vs-10 splits of the 20 baselines (random seed 0).
- V3: Study 2 benchmark-tuned condition against baseline (8 seeds, 2101-2108), BLiMP npi_licensing and Zorro
  npi_licensing. Null as V1.

Reading: if V1 and V2 are both classified word-driven, the screen is "validated on known cases". If either is not,
the screen has failed and Step 1 and Step 2 results are reported as uninterpretable. V3 is reported either way.

False alarms: every seed-versus-seed null comparison is screened with criteria (a) and (b) and classified; (c) is not
applied, because the null defines it. The share of null comparison-by-phenomenon cells that pass and are word-driven is
the false-alarm rate, per family and overall. It is reported beside the published results, which are read against it.

## 7. Step 1: the comparisons already scored (exploratory)

Unchanged inclusion and exclusions from AUDIT_PLAN, GENERALITY_PLAN and AUDIT_DEVIATIONS:
- M1-M4 (Momen; one seed: reported, not classified);
- Y1, Y2 (Yang et al.; Y2 has 2 distinct seeds, so its null is the seed difference within Y2's baseline);
- PP1-PP7 (Pythia pre-pretraining);
- FM1, with both context tokens (start token primary, "." reported beside it);
- ST1-ST12 (curricula and stacking; not structural claims, so they also serve as a check on the labels).
Excluded families (Mita et al.; Renduchintala and Bhatia; FM2) stay excluded.

For every candidate we record whether the source paper claims a gain on that phenomenon (checked from the paper's text
after classification, and reported as claimed / not claimed / no paper).

## 8. Step 2: a wider search (new comparisons; confirmatory)

**Search, done and logged before anything is scored.** Sources:
- ACL Anthology: BabyLM 2023-2026, CoNLL, CMCL, CDL, BlackboxNLP, and ACL/EMNLP/NAACL/EACL main and Findings, 2023-2026;
- arXiv (cs.CL), 2023 to the search date;
- the Hugging Face Hub, searched by the model names and organisations found above.

Search terms: BLiMP, Zorro, minimal pairs, filler-gap, NPI, island, agreement, combined with inductive bias,
structural, syntactic, curriculum, pre-pretraining, data, child-directed, BabyLM.

Any intervention counts (architecture, objective, data, curriculum, tokenization), not only structural priors. A paper
is a **candidate** if it reports a gain on a named BLiMP or Zorro phenomenon or paradigm.

It is **eligible** if:
- the method model and a baseline trained on the same data with the same tokenizer are both public;
- they load in current transformers, or with model code we have read;
- our scoring reproduces the reported accuracy within 5 points (AUDIT_PLAN rule).

Every candidate is listed in `exposure/external/phenomenon_search_log.csv` with its claim, model links and the reason for
inclusion or exclusion. That log is committed before any new model is scored.

**Scoring and analysis.** New models are scored with the unchanged `score_external.py`. The screen of section 5 applies
unchanged, with nulls from the family's own seeds where it has 3 or more. The primary question for each eligible paper is
whether **the phenomenon gain the paper itself claims** is a word-driven candidate. Other phenomena are reported as for
Step 1.

## 9. Reporting (whatever the results)

- The number of comparisons and phenomena examined, the number of candidates and their classes, next to the null
  false-alarm rate. A candidate is not called a finding unless it is word-driven and well above that rate; the paper
  reports counts, not a significance test.
- Every comparison and phenomenon, in a table in the repository.
- In the paper, the result replaces or extends the published-gains part of Section 7, whichever way it comes out.
  "We looked at N claimed phenomenon gains and found none word-driven" is reported as such.

## 10. One look, and what is not done

- `exposure/external/analyze_phenomena.py` is written after this plan is frozen and committed before it is run. It runs
  in three parts, each once: `--part validate` (section 6), then `--part step1`, then `--part step2` after the search log
  is committed. Reruns are only for crashes, logged in AUDIT_DEVIATIONS.md.
- Earlier analysis scripts are not rerun. Their outputs are not changed.
- No model is trained. Retraining a published method (Step 3) would need its own plan.
- Remote model code is read before it is run. No access tokens are used or stored. Models download to E:.
