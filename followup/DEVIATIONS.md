# Deviations from the frozen plans (followup/PLAN_B_FROZEN.md, PLAN_A_FROZEN.md, PLAN_TOK_FROZEN.md)

## B1 (2026-12-09, during scoring of set `base`, before any result was read)
`followup/run_score_B.py` captured the scorers' stderr with the Windows default codec, which raised
UnicodeDecodeError in subprocess's reader thread (logging only; scoring and output were unaffected, and each
model's own check ran). Fixed by decoding as UTF-8 with replacement. The set-`base` invocation already running used
the old code; every later set uses the fixed one. No change to items, scoring or analysis.

## Power check (PLAN_B section 6, step 2), 2026-12-09, before any other set was read
`followup/analyze_B.py --power` on the 20 masked baselines (results/followup/B_analysis/power_B.json):
baseline balanced accuracy mean 71.0, range 40.6-93.0 (19 of 20 above 50); seed SD 12.8 points (upper 90% 16.4).
Under the plan's conservative assumption (arm and baseline independent runs, paired SD = sqrt(2) x 12.8), the power of
the seed TOST at +-2 is 0 for 8 and for 20 seeds at every true effect simulated (0 to 1.5 points). HB1 can therefore
succeed only if arm and same-seed baseline are strongly correlated (shared initialisation and data order), which the
simulation does not credit. The plan is unchanged: HB1 is tested as frozen and the observed paired SD is reported.

## B2 (2026-12-09, before the analysis was run)
PLAN_B section 6 says the analysis runs once, after every set is scored, including Plan A's arms. At the
investigator's request B is completed before A's confirmatory runs. The analysis is therefore run once when sets
base, N, S1, S2 (existing runs), K, C and P are scored. Plan A's arms enter PLAN_B only in descriptive outputs
(S2_descriptive Rdown/Tup contrasts and the HB5 'A ...' rows); these are reported later as an addendum, computed by the
same unchanged analyze_B.py after A's runs are scored. No hypothesis test of PLAN_B uses A's arms.

## A1 (2026-12-12, during the confirmatory runs, before any A accuracy was opened)
A Windows restart at 00:29 on 12 Dec 2026 interrupted Rdown_seed_2113 at about step 10,000 (24 of 40 runs were
trained and scored at that point; their outputs were not opened). As PLAN_A_FROZEN section 8 specifies, the run was
rerun from scratch with the same seed (started 21:30 on 12 Dec). The partial run was moved, unopened, to
E:\followup_scratch\crashed_Rdown_seed_2113_reboot_20261212 and is excluded. No change to code, doses or analysis.

## TOK1 (2026-12-14, after the 24 runs finished, before any TOK accuracy was opened)
`followup/run_TOK.ps1` used `$A` for the arm in its loop and `$a` for the training arguments. PowerShell variable
names are case-insensitive, so the argument list overwrote the arm. `--nudge-spec` was never passed and the
`arm`/`nudge_spec` fields of run_meta.json were written as null. All 24 runs therefore trained without a nudge.
Found by checking each run's config.json (`nudge_entries: []` in the runs named `that_N_*`) before the analysis.
The smoke test had called train_nudge.py directly, so it did not exercise the launcher's loop.
- The 8 `baseline_seed_*` runs are exactly as the plan specifies (the baseline takes no nudge) and are kept. Only
  their run_meta.json `arm` field reads null; the directory name identifies the arm.
- The 16 `that_N_lambda_*` runs (in fact further unnudged baselines) were moved, unopened, to
  E:\followup_scratch\TOK1_launcher_no_nudge_20261214. They are excluded and will not be analysed.
- Fix: the loop variable was renamed (`$cell`), and after training the launcher now checks that the run's
  config.json carries the arm's nudge spec and stops if not. A dry run printed the right arguments for each arm, and
  the guard rejected one of the bad runs' configs. The 16 nudged runs are rerun from scratch with the same seeds.
  No change to the plan, the tokenizer, the training settings, the scoring or the analysis.
- Audit after the fix (14 Dec, about 21:40, during the rerun), with nothing from the analysis opened:
  - Every other launcher variable is distinct under case-folding.
  - The configs of the baseline and new nudged runs differ from Study 2's only in the tokenizer and the commit.
  - The noun contexts that the nudge targets are word-level and come out identical under both tokenizers:
    3,106 N-context word starts in 5,000 corpus sentences, no sentence differing (post hoc script, not committed).
  - While checking exposure_meta.json, one TOK number was seen: the scorer's built-in sanity check for
    baseline_seed_2101 (filler-gap-wh_question_object, 66.75%). It is a single baseline value on a paradigm that
    is not a *that* paradigm, and the nudged runs had not yet been trained, so it carries no information about any
    hypothesis. It is disclosed here; nothing else was opened.
