# Exploratory probes of the Study 1 and Study 2 models: analysis plan

**Status:** exploratory. Fixed and committed before any trained model is scored. Nothing here is a registered test, and no result will be described as confirmatory.

**Why:** reviewers of the draft paper asked two questions the registered studies cannot answer.
1. Does the grammar loss change the models' sensitivity to the filler-gap *dependency*, as opposed to the probability of the word that distinguishes Zorro's pairs?
2. Is the boost to *that* specific to the relative-clause context of the test items, or general across its uses?

## Models

All 184 existing 50%-data models, scored read-only: Study 1 (baseline, real, shuffled, role-permuted, category-only; 72 models trained with the legacy unary scoring) and Study 2 (stage 1 real and shuffled, stage 2 R, T, W, P; 112 models trained with the corrected unary scoring). "Legacy" and "corrected" refer to how the grammar loss was computed during training; evaluation is identical for all models. No model is trained. Each model's object-question Zorro accuracy is rescored as a check and must match its registered value to within 0.002.

## Items (`make_items.py`, seed 2026, 1,000 items per set)

Names and nouns come from Zorro's object-question paradigm; nouns are single tokens labelled N in the real lexicon (40 nouns). Verbs are six obligatorily transitive single-token verbs (make, find, bring, take, hold, get; lexicon feature trans = trans), so that the gap conditions are reliably grammatical or ungrammatical as labelled. The verb is stored with each item.

**Probe A: filler x gap factorial** (design of Wilcox et al., 2018), in a clause-complement frame:

| Condition | Example | Grammatical |
| --- | --- | --- |
| no filler, no gap | Donald knows that the lady could make the plan . | yes |
| no filler, gap | Donald knows that the lady could make . | no |
| filler, no gap | Donald knows what the lady could make the plan . | no |
| filler, gap | Donald knows what the lady could make . | yes |

Each sentence is scored by masked pseudo-log-likelihood (PLL), exactly as in the registered evaluation. The **wh-licensing interaction** per item is

I = [PLL(filler, gap) − PLL(filler, no gap)] − [PLL(no filler, gap) − PLL(no filler, no gap)]

Positive I means a gap is more acceptable after *what* than after *that*. A context-independent preference for *that* or *what* cancels in I, because each filler level is compared with itself. A context-dependent one does not: in a bidirectional model the score of *that* itself depends on whether the clause after it has a gap, and an arm that changes that dependence (T is such an arm) can move I without any change in dependency knowledge. I is therefore split into **I_filler**, the same contrast computed on the *that*/*what* token's score alone, and **I_rest** = I − I_filler, the contrast on every other token. **I_rest is the dependency measure.** The **filler main effect** (mean PLL without filler minus with filler) measures the preference for *that* over *what* in this frame. The share of items with I > 0 and with I_rest > 0 is also reported.

**Probe B: masked log p(*that*)** in three frames: determiner (*Donald saw that lady .*), complementiser (the no-filler, no-gap sentence above) and relativiser (*Donald saw the lady that the plan could make .*, the Zorro frame).

## Estimates (all two-sided, paired by seed, t-based 95% intervals)

| Id | Contrast | Seeds |
| --- | --- | --- |
| E1 | T − R, I and I_rest | 2101–2120 |
| E2 | real − shuffled, I and I_rest, corrected training | 2101–2108 |
| E3a | real − shuffled, I and I_rest, legacy training | 2101–2108 |
| E3b | real − baseline, I and I_rest, legacy training | 2101–2108 |
| E4 | T − R, log p(*that*), in each of the three frames | 2101–2120 |
| E5 | T − R, filler main effect | 2101–2120 |
| E6 | P − R and W − R, interaction | 2101–2120 |
| E7 | (T − R in the relativiser frame) − (T − R in the determiner frame), log p(*that*) | 2101–2120 |

## What each account predicts (stated before scoring)

**Lexical account** (the grammar loss acts mainly through the probability of *that*):
- E1, E2, E3a on I_rest: the dependency measure differs little between arms. As a descriptive guide, "little" means a difference smaller than a quarter of R's own mean I_rest, or an interval that includes zero. (On I itself the lexical account can also produce differences, through I_filler.)
- E5: the filler main effect falls in T relative to R.
- E4: T lowers log p(*that*) in every frame.

**Structural account** (the real grammar improves dependency sensitivity):
- E2 and E3a are positive and E1 is negative on I_rest: real > shuffled and R > T on the dependency measure.

**Context specificity** (E7): a negative E7 means the drop under T is larger in the relativiser frame than in the determiner frame, so the boost is tied to the test context. E7 near zero means the boost is general across uses of *that*. The frames differ in length and in R's baseline log p(*that*), so a difference of log differences is scale-dependent; E7 is reported next to the arm means in each frame and read with that caveat.

These are directions, not decision rules. About 18 estimates are computed, none corrected for multiplicity. With 8 or 20 seeds, a null interval is reported as "no evidence of a difference", not as evidence of absence.

## Reporting

All estimates go in the paper as exploratory, together with the arm means of every measure. Any change to items or estimates after scoring will be listed as a deviation from this plan.
