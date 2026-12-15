# Phase 4: critical-token exposure in minimal-pair benchmarks (exploratory plan)

Written 1 Dec 2026, before any model was scored on these items. Exploratory: nothing here is a
registered test. A pre-registration for the training study (step 4) comes later.

## Why
The follow-up paper (Studies 1 and 2, Claude Doc "A grammar-prior gain on filler-gap minimal pairs depends
largely on one word's lexical category") is rigorous but narrow. Its general lesson, that minimal pairs
differing in one word can be moved by a change to that word's probability, needs to be measured across
benchmarks and validated causally. See the handover (HANDOVER_phase4.md) for the full rationale and the
Fable consult that shaped this plan.

## Step 1: assay check (no training)
Does the phase-3 dependency measure (rest of the wh-licensing interaction, I_rest) rise from 25% to 50% data?
- Run: `exposure/run_probe_25.ps1` (40 models at 25% data), then `py -3.12 exposure/analyze_probe_25.py`.
- Decision: if the baseline's I_rest does not rise reliably (paired CI excludes 0), the measure has not been
  shown to be sensitive. Do not build any claim on a null from it; design a better probe first (e.g. more
  items, a left-to-right model, or a gap-licensing contrast with larger effects).

## Step 2: exposure index and its validation on existing models (no training)
- Items: `exposure/items.json` (frozen; sha256 prefix 9fdc8e8031f3): Zorro 500 pairs per paradigm
  (filler-gap object kept whole, 2,000, for a scoring check), BLiMP 200 per paradigm (lowercased, final
  punctuation split off). 26,400 pairs.
- Score: `exposure/run_scoring.ps1 -Study1Only` first (72 models), then without the flag (all 184).
  Each run gets exposure_pairs.csv.gz (per pair: margin, critical-token term, rest) and exposure_tokens.npz.
- Analyse: `py -3.12 exposure/analyze_exposure.py` -> results/exposure/{paradigm_index.csv, cells.csv, analysis.json}.

Predictions written before scoring:
1. Across (condition, paradigm) cells, the change in accuracy predicted by exchanging only the critical
   tokens' scores tracks the actual change: unfitted R^2 >= 0.5 over all Zorro cells, and higher in the
   critical-token class than in the other classes.
2. Lexicon conditions move critical-token paradigms more than order-only paradigms (mean |delta acc|).
3. Positional account, on BLiMP: lexicons that raise p(that) after an object NP (real, roleperm 4101)
   raise wh_questions_* (that after a noun) more than wh_vs_that_* (that directly after a verb).
4. In the that-relabelled condition (Study 2), BLiMP paradigms with "that" on the bad side
   (wh_vs_that_with_gap*) move in the opposite direction to those with "that" on the good side.
Caveat: BLiMP vocabulary is adult; with an 8k child-directed tokenizer many words fragment, so BLiMP
results are noisier and secondary to Zorro.

## Step 3: checkpoint inventory (desk work)
List public child-scale (BabyLM-style) checkpoints with matched baseline / structural-bias pairs that load
and score with masked or causal PLL. Fewer than ~5 usable pairs -> target EMNLP/ACL or BabyLM, not TACL/CL.

## Step 4: pre-register the grammar-free nudge study (training, ~220 runs)
Primary arm: auxiliary loss lambda * (-log p(that)) at masked positions whose previous word's lexicon category
is N (no grammar). Secondary: insert "that" after random nouns at rate r (also for a small causal model).
Controls: same loss on the placebo "it"; same loss after V (wrong context); context-free bias on "that"; baseline.
Dose: 5 lambda levels including one negative, 8 paired seeds; 20 seeds at top dose for probe equivalence.
Two more critical-token families (only/even, ever). Quantitative prediction: the inference-time offset curve.
Do not start before steps 1-3 are done and the pre-registration is frozen.
