# Generality check: the audit screen on outside model families (fixed 9 Dec 2026, before any of these models is scored)

Why. The audit (AUDIT_PLAN.md) had two usable published pairs (M1, Y2), each with 1-2 seeds. The calibration (AUDIT_DEVIATIONS
D6) and the causal control (D7) showed that the screen needs several seeds per side and a seed-noise reference. This check
runs the unchanged screen on three outside families that release several seeds per arm, a matched baseline and one shared
tokenizer. Two were found by the BabyLM scoping (HANDOVER_phase4_results.md section 8) and one by a new search (9 Dec).
It is a test of the screen on outside models, not a field-level audit.

## 1. Families and comparisons (repos verified on the Hub 9 Dec; no model scored yet)

**PP: Pythia-160M formal-language pre-pretraining** (Hub user sashaboguraev; replicates Hu et al. 2025, "Between circuits and
Chomsky", ACL 2025). GPTNeoX causal LM, 160M, reinitialised; stage 1 = 500 steps of a pre-pretraining source; stage 2 = 10k
steps of OpenWebText. Weights at `stage2/final/` of each repo. Tokenizer: Pythia; tokenizer.json sha256 identical across
the arms checked. Seeds 208, 324, 1024, matched by seed number.
- PP1 `pythia-160m-ppt-shuffle_dyck_steps500` vs `pythia-160m-ppt-baseline` (the structural claim; primary for this family)
- PP2 `control_shuffle_dyck_steps500` vs baseline (the authors' matched control stream)
- PP3 `shuffle_dyck_steps500` vs `control_shuffle_dyck_steps500` (structure net of its control)
- PP4-PP7 `random_numbers_steps500`, `nca_steps500`, `music_steps500`, `c4_ppt_steps500` vs baseline (non-structural sources)

**FM: fleeting-memory transformer** (Hub org fmtmodels; Thamma & Heilbron, TACL 2026; reported BLiMP gain +1.04 pts at 10M,
+2.30 at 100M). nanoGPT-style causal LM, 14M; P = `mask_ee002_em10` (post-softmax recency decay plus echoic buffer),
B = `nomask`. Tokenizer: not on the Hub; taken from the authors' GitHub (drhanjones/fmt-llm,
data/babylm_full_bpe_8k/tokenizer.json, sha256 7b5778bc...; byte-level BPE 8k, lowercasing).
- FM1 (primary) 10M: P vs B paired by seed, seeds 42, 2347, 9, 616, 46674, 6747, 869, 466, 11111 (n = 9). The P repo without
  a seed suffix (6681944) is not used.
- FM2 100M: the 10 P repos carry no seed in their names, so P and B are matched by sorted repo id (unpaired design, flagged).
  Run only if the gate in section 3 passes; otherwise reported as excluded.

**ST: stacking-babylm-2025** (Hub org of that name; no paper or model card found). Llama causal LM, 15-22M, BabyLM 2025
strict-small (training args: dataset stacking-babylm-2025/babylm2025_text_data, subconfig original_strict_small_gold).
Tokenizer stacking-babylm-2025/llama_tokenizer_small_3072, sha256 identical across the repos checked. 13 families x 7 seeds
(43, 123, 456, 789, 1024, 1204, 1578), matched by seed number.
- ST1-ST12: each of CLIMB_Linear, CLIMB_Log, Discrete_Stage_CL_Prop1, Discrete_Stage_CL_Prop2, Discrete_Stage_CL_Lin,
  Continual_Replay_only, Continual_LR_only, Continual_LR_and_Replay, Dynamic_CL_Inf_LR_Only, Dynamic_CL_Replay_and_Inf_LR,
  Gradual_Stacking, Stacking_and_Continual_Pretraining vs Baseline (n = 7).
- None of these is a structural claim (curricula, schedules, layer stacking; Gradual_Stacking and
  Stacking_and_Continual_Pretraining also differ in depth). The family serves as a specificity check of the labels.

## 2. Scoring (exposure/external/score_external.py --causal, unchanged scoring)
- log p(token | BOS + left context) for every non-special token; trailing EOS not scored; fp32; no padding.
- BOS: ST the tokenizer's own `<s>` (id 0, added by its post-processor); PP `<|endoftext|>` (id 0, tok.bos_token_id);
  FM `<|endoftext|>` (id 0, --bos-id 0; the FM tokenizer adds nothing).
- Loader additions (do not change scores of earlier runs): `--tokenizer-dir` (FM tokenizer from GitHub, copied into
  exposure/external/tokenizers/fmt_babylm_full_bpe_8k/); `--loader fmt` (the repo's modelling file, read in full 9 Dec:
  torch/numpy/transformers imports only, no I/O; the model returns last-position logits unless targets are passed, so the
  adapter passes targets = input ids to get full-sequence logits; weights loaded strictly); and a check that the causal
  path loads every weight (no missing keys).
- Smoke tests on <= 200 pairs (--limit) check loading only; their outputs are not analysed.
- Models are downloaded to E: (HF cache), not committed; scores go to results/exposure/external/generality/<run>/.

## 3. Gates (fixed now)
- Every model must reach >= 55% overall accuracy on our items (load or tokenizer failure gives about 50%). A family whose
  baseline fails is reported as excluded.
- FM2 additionally needs the mean accuracy of its 100M B models to be at least that of the 10M B models (the 100M tokenizer
  is unverified; a wrong tokenizer would lower it).

## 4. Analysis (new script exposure/external/analyze_generality.py; analyze_audit.analyze_pair unchanged)
Unigram tables (add-one, as build_unigram), built from:
- PP: the first parquet shard of Skylion007/openwebtext (a sample of the stage-2 corpus);
- FM: BabyLM 2023 strict-small 10M (omarmomen/babylm_10M train.txt, as momen2023), FM tokenizer; also used for FM2 (flagged);
- ST: stacking-babylm-2025/babylm2025_text_data original/10M/*.train, ST tokenizer.

Per comparison:
- the section-5 class (AUDIT_PLAN) at full n, all D1-D5 measures;
- the per-seed gain with a t-interval over seeds;
- the gain placed in a within-family seed-vs-seed null of B models (unchanged analyze_pair). The nulls are:
  - PP: the 6 ordered pairs of baseline seeds (n = 1);
  - FM: all disjoint 5-vs-5 splits of the 10 10M nomask seeds (n = 5, the closest to n = 9);
  - ST: all disjoint 3-vs-3 splits of the 7 Baseline seeds (n = 3).
  Each null reports its class tally and the upper-tail share of the observed gain, D4 and rest-scored gain.

Labels are read as in D6: "structural" means "gain present, not word-shift-like", not evidence of structure.

## 5. Readings (fixed now; all reported whatever they show)
1. **Runs on outside models:** the screen "runs on outside families" if each family passes the gates and analyze_pair
   accepts its comparisons (same token ids).
2. **Gains:** a comparison "has a gain beyond seed noise" if its gain is >= 1 pt, its seed t-interval excludes 0, and it
   exceeds the maximum gain of its family null.
3. **Classes:** for each comparison with a gain beyond seed noise, the class is the finding.
   - "word-shift" for a published method (FM1, FM2, PP1) is the result the audit was built to detect.
   - "structural" is read as in D6.
4. **ST specificity:** the share of ST comparisons with gain >= 1 that are labelled "structural". None of these methods is
   structural, so a high share extends D6 to outside models.
5. **PP:** PP1 is read against PP2 and PP3. A shuffle-Dyck gain that its control stream also produces is not specific to
   the formal language.

One look: analyze_generality.py is committed before it is run. It is run once on the full set; reruns only for crashes,
with the reason logged in AUDIT_DEVIATIONS.md.
