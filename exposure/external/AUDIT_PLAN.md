# Phase 4 audit: are published structural-prior gains on minimal pairs critical-word shifts?

Written 2 Dec 2026, before any per-paradigm comparison of a structural model with its baseline was computed.
At the time of writing, external models are being downloaded and scored (exposure/external/score_external.py);
only each model's overall accuracy is looked at, to validate the scoring against the papers.
Commit this file before the analysis script is run; its git hash is the timestamp.

## 1. Question
In our own models, the grammar-loss gain on BLiMP/Zorro is carried by the log-probabilities of a few critical
words, chiefly *that*, and several of the paradigms involved are decided entirely by word frequency
(results/exposure/robustness/). Does the same hold for structural priors published by other groups?

## 2. Models (fixed now; exposure/CHECKPOINT_INVENTORY.md)
Matched pairs, structural model P against its baseline B (same data, tokenizer, training pipeline):
- M1-M2 Momen et al. 2023: transformer_base_final_2 vs structformer_s1_final_with_pos, structformer_s2_final_with_pos
  (masked LMs).
- M3-M4 Momen 2024: tf_babylm_1 vs sf_babylm_1, sf_ip_babylm_1 (masked LMs).
- Y1 Yang et al. 2026: linear_only_chunk_{0,96,128} vs linear_dyck_chunk_{0,96,128} (causal, 3 seeds).
- Y2 Yang et al. 2026: linear_only_{0,96,128} vs TPT_10Mf_{0,96,128} (causal, 3 seeds; seed-label caveat).
- Secondary, with caveats (reported separately): Mita et al. 2026 (Dyck, MP-struct, BCC vs baseline; multilingual
  data); Momen StructRoBERTa family (baseline not used in the paper).
- Positive control: Renduchintala & Bhatia 2026, targeted synthetic BLiMP data vs random synthetic data. Its gains
  should load on critical tokens by construction.
- In-house reference: our 184 models (results/exposure/).
A model that cannot be loaded, or whose overall BLiMP accuracy under our scoring differs from the paper's by more
than 5 points without an explained scoring difference, is excluded and listed with the reason. No other exclusions.

## 3. Scoring
- Items: the frozen exposure/items.json (26,400 Zorro + BLiMP pairs).
- Masked LMs: pseudo-log-likelihood per token, as exposure/score_pairs.py. Causal LMs: log p(token | left context)
  per token, with each model's own input format (e.g. TPT's `<s>`/`<eos>`).
- Critical tokens: the token-level multiset difference of the pair under that model's tokenizer.
  critical = summed critical-token log p (good) − (bad); rest = margin − critical.
  For causal models the rest term also contains the critical word's effect on later tokens; this is stated, not
  corrected.
- Unigram table for each model family from its own training corpus and tokenizer (BabyLM strict-small 10M for
  Momen and Yang; as released for the others). If the corpus is not available, the BabyLM 10M corpus is used and
  flagged.

## 4. Measures (per pair P vs B; seeds averaged where there are several)
- D1: Δacc per paradigm, and overall BLiMP and Zorro Δacc.
- D2: exchange prediction. For every item, replace P's critical term with B's (and B's with P's) and recompute
  accuracy; predicted Δacc is the change this produces, as in exposure/analyze_exposure.py P1.
  Unfitted R² of actual on predicted over critical-token paradigms, and over all paradigms.
- D3: frequency alignment. On frequency-decided paradigms (unigram accuracy ≥ .95 or ≤ .05 under that model's
  tokenizer and corpus), the mean Δacc signed by the unigram's direction (positive = moved towards what frequency
  picks).
- D4: order-only Δacc (paradigms whose pairs are token-multiset ties under that tokenizer).
- D5: frequency-controlled score: overall Δacc when each pair is scored by rest (margin − critical), and by SLOR.

## 5. Predictions and classification (fixed now)
Word-shift account, for a pair with an overall BLiMP+Zorro gain ≥ 1 point:
- A1: D2 R² over critical-token paradigms ≥ 0.5.
- A2: D3 > 0 (its 95% CI over paradigms, or over seeds where there are 3, excludes 0).
- A3: the D5 rest-scored gain is less than half the raw gain.
Structural account: D4 mean gain ≥ 2 points, or the rest-scored gain ≥ the raw gain.
Classification per pair: "word-shift" if A1-A3 all hold and the structural criterion fails; "structural" if the
structural criterion holds and A1 fails; "mixed" otherwise; "no gain" if the overall gain is < 1 point.
All pairs are reported, whatever class they fall in. The positive control must come out "word-shift"; if it does
not, the classification is uninformative and the paper says so.

## 6. Outputs
exposure/external/analyze_audit.py (written after this plan is committed) -> results/exposure/external/audit.json,
audit_per_paradigm.csv, and a figure of actual vs predicted Δacc per pair.
