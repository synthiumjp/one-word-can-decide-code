# Causal positive control for the audit screen (fixed 8 Dec 2026, before any causal run)

Why. The audit's positive control (AUDIT_DEVIATIONS D4) used masked LMs with matched seeds and n = 4-20 runs per arm.
The published pairs are causal (Yang) or single-seed (Momen M1). This control asks whether the screen's word-shift
criteria (AUDIT_PLAN section 5, A1-A3) still pick out a known word shift in a causal LM, at n = 4 and at n = 1, and how
often a known word shift is labelled "structural".

Models. nudge/train_nudge_causal.py: GPT-2 with the BabyBERTa sizes (4 layers, 256 hidden, 4 heads, 2048 inner),
otherwise identical to the nudge grid (50% AO-CHILDES, phase1 tokenizer, 50k steps, batch 32, unlikelihood loss for
negative lambdas). Scored with exposure/external/score_external.py --causal (log p(token | [CLS] + left context)).

Arms (16 runs, seeds 2101-2104 each; no pilot, no dose chosen from outcomes):
- causal_baseline
- causal_that_N: that:0.003:N (the MLM top dose)
- causal_benchtuned_low: the MLM benchmark-tuned spec (even/ever/what -0.5, only/that +0.003, ANY)
- causal_benchtuned_high: the same words at +0.3 / -5 (to reach gains of the size of the published ones)

Analysis (exposure/external/analyze_audit.py analyze_pair, unchanged; in-house unigram table):
1. Each arm vs causal_baseline, seed-matched, n = 4: class reported.
2. Each arm vs causal_baseline at n = 1: the 4 seed-matched and the 16 all-pairs comparisons; share labelled
   "word-shift", "structural", "mixed", "no gain".
3. Null: causal_baseline seed vs seed, 12 ordered pairs, n = 1.
Reading, fixed now: the screen "detects word shifts in causal LMs" if every arm with a gain >= 1 point is "word-shift"
at n = 4. It is "usable at n = 1" if, among n = 1 comparisons with gain >= 1 point, at least half are "word-shift" and
at most 10% are "structural". Both are reported whatever they show.
