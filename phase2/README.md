# Phase 2

Two-stage study registered in `PREREGISTRATION.md`. Stage 1 reruns the real and shuffled lexicons with the unary scoring error corrected. Stage 2 changes the category of one word at a time (*that*, *what*, and a placebo, *it*) and compares each with the unmodified real lexicon.

## Files

- `PREREGISTRATION.md`: the registration.
- `run_phase2.ps1`: runner for both stages (Windows PowerShell).
- `score_one_token.py`: the registered one-token outcome for one run.
- `analyze_phase2.py`: the registered analysis; stage 1 writes the decision file that fixes stage 2's scoring mode.
- `make_one_word_lexicons.py`: writes, or with `--check` verifies, the three one-word lexicons.
- `grammar_category_shares.py`: the category shares quoted in the registration.
- `tests/`: `python -m pytest phase2/tests -q` (21 tests: the corrected scorer against an independent reference; the analysis on synthetic results).

Code changed outside this folder: `src/grammar/inside_outside.py` (new `unary_mode`, default `legacy`) and `scripts/train_constrained.py` (new `--unary-mode`, default `legacy`). With the defaults both behave exactly as at the Phase 1A commit.

## Order of work

1. Tests, then a dry run of both stages:
   `powershell -ExecutionPolicy Bypass -File .\phase2\run_phase2.ps1 -DryRun`
   `powershell -ExecutionPolicy Bypass -File .\phase2\run_phase2.ps1 -Stage2 -DryRun -AssumeMode correct`
2. Two 1,000-step smoke runs with seed 7, `--unary-mode correct`, one with the real lexicon and one with `lexicon_that_comp.json`, without evaluation.
3. Commit, register on OSF, then stage 1:
   `powershell -ExecutionPolicy Bypass -File .\phase2\run_phase2.ps1`
4. When all 32 runs are done: `py -3.12 phase2\analyze_phase2.py --stage 1`
5. Stage 2: `powershell -ExecutionPolicy Bypass -File .\phase2\run_phase2.ps1 -Stage2`
6. When all 80 runs are done: `py -3.12 phase2\analyze_phase2.py --stage 2`

## Not tested

The PowerShell runner could not be executed in the environment where it was written; it follows `phase1/run_phase1_direct.ps1`, which ran. Nothing here has run on a GPU. Run times for the corrected scorer are not measured.

A run that fails twice is excluded by adding its name to `results\phase2\excluded_runs.txt` (section 8 of the registration).
