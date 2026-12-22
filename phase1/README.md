# Phase 1A: confirmatory replication

Tests, on new seeds, the exploratory finding of the CDL paper: the real-grammar
loss beats a random-grammar loss on filler-gap accuracy. Design, hypotheses and
the stop rule are in `PREREGISTRATION.md`.

## Before filing the registration

1. Read `PREREGISTRATION.md` and edit it. The choices that are yours: 8 seeds,
   the +/-3 pp equivalence margin, and whether the 25% cell stays in stage 2.
2. Commit this folder so the registration can cite a commit hash.
3. Dry run. Nothing is trained:

   ```powershell
   .\phase1\run_phase1_direct.ps1 -DryRun
   .\phase1\run_phase1_direct.ps1 -DryRun -Stage2
   ```

4. Two smoke runs, as section 8 of the registration states (seed 7, 1,000
   steps, no evaluation). If you do something different, edit section 8 to match.

   ```powershell
   $root = "<repo>"
   $common = @("--seed", 7, "--lambda-constraint", 0.5, "--max-steps", 1000,
               "--batch-size", 32, "--grammar-every-n-steps", 4, "--max-grammar-words", 12,
               "--data-path", "$root\data\subsampled\childes_50pct\ao-childes.txt",
               "--lexicon-path", "$root\data\lexicon\lexicon.json",
               "--baseline-tokenizer", "$root\phase1\tokenizer")
   py -3.12 "$root\scripts\train_constrained.py" @common --output-dir "$root\results\phase1_smoke\grammar"
   py -3.12 "$root\scripts\train_constrained.py" @common --output-dir "$root\results\phase1_smoke\category" --aux-mode category
   ```

5. File on OSF under the original project (OSF link withheld for review), then launch.

## Running

```powershell
.\phase1\run_phase1_direct.ps1            # stage 1, resume-safe
py -3.12 phase1\analyze_phase1.py --results-dir results\phase1_direct --out results\phase1_direct\analysis.json
```

Only if H1 is supported:

```powershell
.\phase1\run_phase1_direct.ps1 -Stage2
py -3.12 phase1\analyze_phase1.py --results-dir results\phase1_direct --out results\phase1_direct\analysis.json
```

The analysis writes `analysis.json`, a per-seed table and a per-run table.

## Cost on the RX 7900 GRE

| Stage | Runs | Estimate |
|---|---|---|
| 1 | 40 | about 50 hours |
| 2, 50% arms | 32 | up to about 42 hours |
| 2, 25% cell | 40 | about 31 hours |

Estimates come from the recorded durations of the original runs. Leave
checkpoints in place for stage 1 (about 57 GB) so training dynamics can be
examined later. `-PruneCheckpoints` is there for stage 2 if disk is short.

## Requirements on the training machine

- `data\subsampled\childes_50pct\ao-childes.txt` and `childes_25pct`
- `data\zorro` populated
- the lexicons in `data\lexicon`, including the three `lexicon_rolepermuted_*.json`
  files added with this folder (regenerate with
  `generate_role_permuted_lexicon.py --seed 4101`, 4102, 4103)
- `phase1\tokenizer\tokenizer.json`, the original tokenizer. The runner checks
  its md5 before starting.

## Checking the analysis script

It reproduces the published cells from the original data:

```powershell
py -3.12 phase1\analyze_phase1.py --legacy --data-frac 50 --lambda 0.5
py -3.12 phase1\analyze_phase1.py --legacy --data-frac 25 --lambda 0.5
```

Run-level Cohen's d comes out at 2.82 and 2.41, matching the paper.

## Not yet tested

- `run_phase1_direct.ps1` has not been executed on Windows. Dry run first.
- The category-only loss was unit-tested and run for 200 steps on CPU with a
  synthetic corpus. It has not been run on the GPU or on AO-CHILDES. Step 4
  covers that.
- Stage 2 paths in the analysis were exercised with placeholder data only.
