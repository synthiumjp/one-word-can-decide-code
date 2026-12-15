# Word-frequency robustness of the critical-token result (exploratory)

Dated 2 December 2026. Exploratory; written before any of the analyses below were computed.

## Question
Are condition differences in paradigm accuracy, carried by the critical tokens (chiefly "that"), just
a word-frequency artefact?

## Analyses (existing data only, CPU)
1. Unigram table per training corpus (50% and 25% AO-CHILDES), tokenised with phase1/tokenizer as in
   training (max_length 128, special tokens excluded), add-one smoothed log probabilities.
2. Per pair, with the matching corpus: (a) unigram sum margin good-bad over all tokens, (b) the same over
   critical tokens only (critical_mask of exposure/score_pairs.py), (c) SLOR-style margin = model margin
   minus (a); also a per-token-mean variant.
3. Per paradigm: unigram-model accuracy beside baseline and real-grammar-loss model accuracy (50%).
4. Contrasts (real - baseline; T relabelling arm - R, as in analyze_exposure.py) re-run on SLOR
   accuracy, and the critical-token exchange R^2 (P1) recomputed on SLOR margins.
5. Correlation across pairs between the unigram critical margin and the baseline models' critical term.
6. Ties: pairs with identical token multisets per paradigm; do they coincide with the order-only class.

## What would undercut the main claim
- Unigram-model accuracy on the "that" paradigms near that of the baseline/real models (frequency alone
  suffices), or the baseline critical term being largely explained by the unigram critical margin
  (high correlation, high R^2) rather than context-dependent.
- The real - baseline gain on the "that" paradigms vanishing or reversing under SLOR scoring.
- The exchange-prediction R^2 collapsing under SLOR margins.
Note: the SLOR correction is a per-pair constant shared by all models on a corpus, so it moves the
decision threshold, not the model-to-model difference in margin; contrast changes are expected to be
modest unless the threshold shift lands in the dense region of margins.
