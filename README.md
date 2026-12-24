# Materials for "One word can decide: minimal-pair gains alone cannot identify structural learning"

This repository contains the code, test items, registered plans, per-model scores and logs behind the paper. It is anonymised for review: author names and local file paths have been replaced (paths appear as `<repo>` or under a user called `anon`). Model weights, the training corpus and third-party checkpoints are not included. The corpus (AO-CHILDES) is downloaded by `src/data/download.py`, and the third-party models are listed with their exact Hugging Face revisions in Appendix E of the paper.

## Where each part of the paper lives

| Paper | Plans and deviations | Code | Results |
|---|---|---|---|
| Model and grammar-based loss (all studies) | | `src/`, `scripts/train_constrained.py`, `scripts/train_babyberta.py`, `configs/`, `data/lexicon/` | |
| Study 1: replication | `phase1/PREREGISTRATION.md` | `phase1/` | `results/phase1_direct/` |
| Study 1: relabelling one word | `phase2/PREREGISTRATION.md` | `phase2/`, `phase2_explore/` | `results/phase2/` |
| Study 1: probes | `phase3_probe/PLAN.md` | `phase3_probe/` | `results/phase3_probe/` |
| Study 1: holding the grammar fixed (dose-matched) | `followup/PLAN_A_FROZEN.md` | `followup/train_grammar_nudge.py`, `followup/run_A.ps1`, `followup/analyze_A.py` | `results/followup/A/`, `results/followup/A_analysis/`, `results/followup/A_equiv/` |
| Study 2: single-word nudges | `nudge/PREREGISTRATION.md`, `nudge/DEVIATIONS.md` | `nudge/` | `results/nudge/` |
| Study 2: second tokenizer | `followup/PLAN_TOK_FROZEN.md` | `followup/make_tokenizer_TOK.py`, `followup/tokenizer_TOK/`, `followup/run_TOK.ps1`, `followup/analyze_TOK.py` | `results/followup/TOK/`, `results/followup/TOK_analysis/` |
| Study 3: balanced filler-gap test | `followup/PLAN_B_FROZEN.md` | `followup/make_items_B.py`, `followup/items_B*.json`, `followup/score_B.py`, `followup/analyze_B.py`, `followup/exploratory_*.py` | `results/followup/B/`, `results/followup/B_analysis/` |
| Section 3 item set and scoring | `exposure/PLAN.md` | `exposure/make_items.py`, `exposure/items.json`, `exposure/score_pairs.py` | `results/exposure/` |
| Section 7 diagnostic and published comparisons | `exposure/external/AUDIT_PLAN.md`, `CAUSAL_CONTROL_PLAN.md`, `GENERALITY_PLAN.md`, `AUDIT_DEVIATIONS.md` | `exposure/external/` | `results/exposure/external/` |
| Appendix B.6: phenomenon-level search (validation only) | `exposure/external/PHENOMENON_PLAN.md` | `exposure/external/analyze_phenomena.py` | `results/exposure/external/phenomena/` |
| Deviations for Studies 1 and 3 and the second tokenizer | `followup/DEVIATIONS.md` | | |
| Figures | | `paper/phase4/make_figures.py`, `paper/phase4/make_figure2.py` | |

Analysis scripts were each run once on the committed outputs. Scripts and outputs marked exploratory or post hoc are not part of any registered test. Commit identifiers quoted in the plans and logs refer to the timestamped development repository, which will be linked, with the OSF registrations, after review.

## Environment

Python 3.10 or later; see `environment.yml` and `pyproject.toml`. Training scripts expect a GPU. The `.ps1` launchers were used on Windows; each calls the Python scripts with the arguments shown, so they can be translated directly to other shells.
