# ==============================================================================
# followup/run_A.ps1   (followup/PLAN_A_FROZEN.md)
#
# -Pilot : seed 9001; R, T (no nudge), R-down at lambda -0.25/-0.5/-1, T-up at 0.001/0.002/0.004 (8 runs)
#          -> results\followup\A_pilot\
# -E2101 : equivalence check E-b: seed 2101, real lexicon, no nudge, full run -> results\followup\A_equiv\
# (none) : confirmatory grid, seeds 2101-2120 x { Rdown, Tup } at the frozen doses -> results\followup\A\
#          Refuses to run unless followup\PLAN_A_FROZEN.md exists and the tree is clean for the training,
#          scoring and plan files.
#
# Every setting other than lexicon and nudge is that of phase2\run_phase2.ps1 stage 2.
# Blindness: nothing here prints or logs accuracies. Pilot runs are scored (score_pairs) only so that
# log p(that) can be read from exposure_tokens.npz; their eval/score output goes to files nobody opens
# before freezing.
# Resume-safe: a run whose exposure_meta.json and one_token.json exist is skipped.
# ==============================================================================
param([switch]$Pilot, [switch]$E2101, [switch]$DryRun)

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$PYTHON = "py"; $PV = "-3.12"
$ROOT = "<repo>"

$DATA = Join-Path $ROOT "data\subsampled\childes_50pct\ao-childes.txt"
$TOK  = Join-Path $ROOT "phase1\tokenizer"
$LEX_R = Join-Path $ROOT "data\lexicon\lexicon.json"
$LEX_T = Join-Path $ROOT "data\lexicon\lexicon_that_comp.json"

# ---- frozen doses (filled in from PLAN_A_FROZEN.md section 4 at freezing) ----
$LAMBDA_RDOWN = -0.254
$LAMBDA_TUP   = 0.00161

if ($Pilot) {
    $OUT = Join-Path $ROOT "results\followup\A_pilot"
    $runs = @(
        @{ Name = "R_none_seed_9001";       Lex = $LEX_R; Lam = $null;   Seed = 9001 },
        @{ Name = "T_none_seed_9001";       Lex = $LEX_T; Lam = $null;   Seed = 9001 },
        @{ Name = "Rdown_m0.25_seed_9001";  Lex = $LEX_R; Lam = -0.25;   Seed = 9001 },
        @{ Name = "Rdown_m0.5_seed_9001";   Lex = $LEX_R; Lam = -0.5;    Seed = 9001 },
        @{ Name = "Rdown_m1_seed_9001";     Lex = $LEX_R; Lam = -1;      Seed = 9001 },
        @{ Name = "Tup_0.001_seed_9001";    Lex = $LEX_T; Lam = 0.001;   Seed = 9001 },
        @{ Name = "Tup_0.002_seed_9001";    Lex = $LEX_T; Lam = 0.002;   Seed = 9001 },
        @{ Name = "Tup_0.004_seed_9001";    Lex = $LEX_T; Lam = 0.004;   Seed = 9001 }
    )
} elseif ($E2101) {
    $OUT = Join-Path $ROOT "results\followup\A_equiv"
    $runs = @( @{ Name = "R_none_newscript_seed_2101"; Lex = $LEX_R; Lam = $null; Seed = 2101 } )
} else {
    if (-not (Test-Path (Join-Path $ROOT "followup\PLAN_A_FROZEN.md"))) { throw "PLAN_A not frozen" }
    if ($null -eq $LAMBDA_RDOWN -or $null -eq $LAMBDA_TUP) { throw "doses not set" }
    $dirty = wsl.exe -e git -C <repo> status --porcelain -- followup scripts nudge exposure phase2 src data/lexicon phase1/tokenizer
    if ($LASTEXITCODE -ne 0) { throw "git status failed (exit $LASTEXITCODE); refusing to run" }
    if ($dirty) { throw "uncommitted changes in training/scoring/plan files:`n$dirty" }
    $OUT = Join-Path $ROOT "results\followup\A"
    $runs = @()
    foreach ($s in 2101..2120) {
        $runs += @{ Name = "Rdown_seed_$s"; Lex = $LEX_R; Lam = $LAMBDA_RDOWN; Seed = $s }
        $runs += @{ Name = "Tup_seed_$s";   Lex = $LEX_T; Lam = $LAMBDA_TUP;   Seed = $s }
    }
}

New-Item -ItemType Directory -Path $OUT -Force | Out-Null
$LOG = Join-Path $OUT "grid_log.txt"
function Write-Log($m) { $l = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m; Add-Content -Path $LOG -Value $l; Write-Host $l }
$gitCommit = (wsl.exe -e git -C <repo> rev-parse HEAD)

foreach ($r in $runs) {
    $runDir = Join-Path $OUT $r.Name
    $model = Join-Path $runDir "final_model"
    $zorro = Join-Path $runDir "zorro_eval.json"
    if ((Test-Path (Join-Path $runDir "exposure_meta.json")) -and (Test-Path (Join-Path $runDir "one_token.json"))) { continue }

    $args_ = @($PV, (Join-Path $ROOT "followup\train_grammar_nudge.py"),
        "--output-dir", $runDir, "--seed", $r.Seed, "--lambda-constraint", "0.5",
        "--lexicon-path", $r.Lex, "--max-steps", "50000", "--data-path", $DATA, "--batch-size", "32",
        "--grammar-every-n-steps", "4", "--max-grammar-words", "12", "--save-steps", "10000",
        "--baseline-tokenizer", $TOK, "--unary-mode", "correct")
    if ($null -ne $r.Lam) {
        $args_ += @("--nudge-word", "that", "--nudge-lambda", $r.Lam, "--nudge-context-category", "N",
                    "--nudge-lexicon", $LEX_R)
    }
    if ($DryRun) { Write-Host ("[plan] {0}: {1}" -f $r.Name, ($args_ -join " ")); continue }

    New-Item -ItemType Directory -Path $runDir -Force | Out-Null
    if (-not ((Test-Path $model) -and (Test-Path $zorro))) {
        if (Test-Path $model) { Remove-Item $model -Recurse -Force }
        if (Test-Path $zorro) { Remove-Item $zorro -Force }
        [ordered]@{ name = $r.Name; seed = $r.Seed; lexicon = $r.Lex; nudge_lambda = $r.Lam; git_commit = "$gitCommit";
                    started = (Get-Date -Format "yyyy-MM-ddTHH:mm:ss") } |
            ConvertTo-Json | Set-Content -Path (Join-Path $runDir "run_meta.json") -Encoding UTF8
        Write-Log "START $($r.Name)"
        $t0 = Get-Date
        & $PYTHON @args_ *> (Join-Path $runDir "train.log")
        if (-not (Test-Path $model)) { Write-Log "FAILED $($r.Name) : training"; continue }
        & $PYTHON $PV (Join-Path $ROOT "scripts\evaluate_zorro.py") --model-path $model --output $zorro *> (Join-Path $runDir "eval.log")
        if (-not (Test-Path $zorro)) { Write-Log "FAILED $($r.Name) : evaluation"; continue }
        Write-Log ("TRAINED {0} ({1} min)" -f $r.Name, [math]::Round(((Get-Date) - $t0).TotalMinutes, 1))
    }
    & $PYTHON $PV (Join-Path $ROOT "exposure\score_pairs.py") --run-dir $runDir *> (Join-Path $runDir "score.log")
    & $PYTHON $PV (Join-Path $ROOT "phase2\score_one_token.py") --run-dir $runDir *> (Join-Path $runDir "one_token.log")
    if ((Test-Path (Join-Path $runDir "exposure_meta.json")) -and (Test-Path (Join-Path $runDir "one_token.json"))) {
        Write-Log "SCORED $($r.Name)"
        Get-ChildItem -Path $runDir -Directory -Filter "checkpoint-*" | Remove-Item -Recurse -Force
    } else { Write-Log "FAILED $($r.Name) : scoring" }
}
Write-Log "FINISHED"
