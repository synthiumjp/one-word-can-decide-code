# ==============================================================================
# phase1/run_phase1_direct.ps1
# Phase 1A: confirmatory replication of the filler-gap specificity result
# (see phase1/PREREGISTRATION.md)
#
# Stage 1 (default): 50% data, lambda 0.5, 8 NEW seeds x
#          { baseline, real grammar, 3 random-grammar lexicons }          = 40 runs
# Stage 2 (-Stage2; run ONLY if H1 is supported in stage 1):
#          50% data: 8 seeds x { 3 role-permuted lexicons, category-only } = 32 runs
#          25% data: 8 seeds x { baseline, real, 3 random lexicons }       = 40 runs
#
# All training settings are those of run_sample_efficiency_grid.ps1 and
# run_random_grammar_grid.ps1. As in the original study, every run uses the one
# tokenizer trained on the full corpus (phase1\tokenizer). Only the seeds are new.
#
# Usage:
#   .\phase1\run_phase1_direct.ps1 -DryRun           # print the plan, run nothing
#   .\phase1\run_phase1_direct.ps1                   # run / resume stage 1
#   .\phase1\run_phase1_direct.ps1 -Stage2           # run / resume stage 2
#   -PruneCheckpoints  deletes a run's intermediate checkpoint-* folders once it
#                      has been evaluated (final_model is kept)
# Resume-safe: a run whose zorro_eval.json exists is skipped.
# ==============================================================================

param(
    [switch]$DryRun,
    [switch]$PruneCheckpoints,
    [switch]$Stage2
)

# ROCm/HIP writes benign warnings to stderr; "Stop" would abort on them.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"

# --- Configuration (frozen by the pre-registration; do not edit after filing) ---
$PYTHON         = "py"
$PYTHON_VERSION = "-3.12"
$PROJECT_ROOT   = "<repo>"

$SEEDS             = @(2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108)
$LAMBDA            = 0.5
$BATCH_SIZE        = 32
$GRAMMAR_EVERY_N   = 4
$MAX_GRAMMAR_WORDS = 12

$TOKENIZER_DIR = Join-Path $PROJECT_ROOT "phase1\tokenizer"
$TOKENIZER_MD5 = "c204eec1890da2004c382ddc0d90997c"

$RESULTS_DIR = Join-Path $PROJECT_ROOT "results\phase1_direct"
$LOG_FILE    = Join-Path $RESULTS_DIR "grid_log.txt"

# Data cells: steps scale with data so that epochs stay constant (as in the original)
$CELLS = @{
    50 = @{ Data = "data\subsampled\childes_50pct\ao-childes.txt"; Steps = 50000 }
    25 = @{ Data = "data\subsampled\childes_25pct\ao-childes.txt"; Steps = 25000 }
}

$LEX_REAL = "data\lexicon\lexicon.json"
$LEX_RANDOM = @{
    "99"    = "data\lexicon\lexicon_random.json"
    "2026"  = "data\lexicon\lexicon_random_additionpermutation2026.json"
    "31415" = "data\lexicon\lexicon_random_additionpermutation31415.json"
}
$LEX_ROLE = @{
    "4101" = "data\lexicon\lexicon_rolepermuted_4101.json"
    "4102" = "data\lexicon\lexicon_rolepermuted_4102.json"
    "4103" = "data\lexicon\lexicon_rolepermuted_4103.json"
}

function New-Arm {
    param([int]$Frac, [string]$Condition, [string]$LexId, [string]$Lexicon, [string]$AuxMode)
    return @{ Frac = $Frac; Condition = $Condition; LexId = $LexId; Lexicon = $Lexicon; AuxMode = $AuxMode }
}

function Get-CoreArms {
    param([int]$Frac)
    $arms = @()
    $arms += New-Arm $Frac "baseline" "none" "" ""
    $arms += New-Arm $Frac "real_grammar" "real" $LEX_REAL "grammar"
    foreach ($id in @("99", "2026", "31415")) {
        $arms += New-Arm $Frac "random_grammar" $id $LEX_RANDOM[$id] "grammar"
    }
    return $arms
}

if ($Stage2) {
    $ARMS = @()
    foreach ($id in @("4101", "4102", "4103")) {
        $ARMS += New-Arm 50 "role_permuted_grammar" $id $LEX_ROLE[$id] "grammar"
    }
    $ARMS += New-Arm 50 "category_only" "real" $LEX_REAL "category"
    $ARMS += Get-CoreArms 25
    $stageLabel = "STAGE 2"
} else {
    $ARMS = Get-CoreArms 50
    $stageLabel = "STAGE 1"
}

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Write-Host $line
    if (-not $DryRun) { Add-Content -Path $LOG_FILE -Value $line }
}

function Get-RunName {
    param($Arm, [int]$Seed)
    $prefix = "$($Arm.Frac)pct"
    switch ($Arm.Condition) {
        "baseline"              { return "${prefix}_baseline_seed_$Seed" }
        "real_grammar"          { return "${prefix}_real_lambda_${LAMBDA}_seed_$Seed" }
        "random_grammar"        { return "${prefix}_random_lex$($Arm.LexId)_lambda_${LAMBDA}_seed_$Seed" }
        "role_permuted_grammar" { return "${prefix}_roleperm_lex$($Arm.LexId)_lambda_${LAMBDA}_seed_$Seed" }
        "category_only"         { return "${prefix}_category_only_lambda_${LAMBDA}_seed_$Seed" }
    }
}

# --- Preflight ---
Write-Host "`n=== PREFLIGHT ($stageLabel) ===" -ForegroundColor Cyan
$ok = $true
$required = @((Join-Path $TOKENIZER_DIR "tokenizer.json"),
              (Join-Path $PROJECT_ROOT "scripts\train_babyberta.py"),
              (Join-Path $PROJECT_ROOT "scripts\train_constrained.py"),
              (Join-Path $PROJECT_ROOT "scripts\evaluate_zorro.py"))
foreach ($arm in $ARMS) {
    $required += (Join-Path $PROJECT_ROOT $CELLS[$arm.Frac].Data)
    if ($arm.Lexicon) { $required += (Join-Path $PROJECT_ROOT $arm.Lexicon) }
}
foreach ($path in ($required | Select-Object -Unique)) {
    if (Test-Path $path) { Write-Host "  [OK]   $path" -ForegroundColor Green }
    else { Write-Host "  [FAIL] missing: $path" -ForegroundColor Red; $ok = $false }
}
if ($ok) {
    $hash = (Get-FileHash -Path (Join-Path $TOKENIZER_DIR "tokenizer.json") -Algorithm MD5).Hash.ToLower()
    if ($hash -eq $TOKENIZER_MD5) { Write-Host "  [OK]   tokenizer matches the original ($hash)" -ForegroundColor Green }
    else { Write-Host "  [FAIL] tokenizer md5 $hash, expected $TOKENIZER_MD5" -ForegroundColor Red; $ok = $false }
}
if (-not $ok) { exit 1 }

$gitCommit = (& git -C $PROJECT_ROOT rev-parse HEAD 2>$null)
if (-not $gitCommit) { $gitCommit = "unknown" }

if (-not $DryRun -and -not (Test-Path $RESULTS_DIR)) {
    New-Item -ItemType Directory -Path $RESULTS_DIR -Force | Out-Null
}

$total = $SEEDS.Count * $ARMS.Count
$done = 0; $skipped = 0; $failed = 0
Write-Log "PHASE 1A $stageLabel GRID: $total runs | lambda=$LAMBDA | commit=$gitCommit"

foreach ($seed in $SEEDS) {
    foreach ($arm in $ARMS) {
        $runName     = Get-RunName $arm $seed
        $runDir      = Join-Path $RESULTS_DIR $runName
        $zorroOutput = Join-Path $runDir "zorro_eval.json"
        $modelPath   = Join-Path $runDir "final_model"
        $dataFile    = Join-Path $PROJECT_ROOT $CELLS[$arm.Frac].Data
        $maxSteps    = $CELLS[$arm.Frac].Steps

        if (Test-Path $zorroOutput) { $skipped++; continue }

        if ($arm.Condition -eq "baseline") {
            $trainArgs = @(
                $PYTHON_VERSION, (Join-Path $PROJECT_ROOT "scripts\train_babyberta.py"),
                "--output-dir", $runDir,
                "--seed", $seed,
                "--max-steps", $maxSteps,
                "--batch-size", $BATCH_SIZE,
                "--data-path", $dataFile,
                "--baseline-tokenizer", $TOKENIZER_DIR
            )
        } else {
            $trainArgs = @(
                $PYTHON_VERSION, (Join-Path $PROJECT_ROOT "scripts\train_constrained.py"),
                "--output-dir", $runDir,
                "--seed", $seed,
                "--lambda-constraint", $LAMBDA,
                "--lexicon-path", (Join-Path $PROJECT_ROOT $arm.Lexicon),
                "--max-steps", $maxSteps,
                "--data-path", $dataFile,
                "--batch-size", $BATCH_SIZE,
                "--grammar-every-n-steps", $GRAMMAR_EVERY_N,
                "--max-grammar-words", $MAX_GRAMMAR_WORDS,
                "--save-steps", "10000",
                "--baseline-tokenizer", $TOKENIZER_DIR
            )
            # Only the category-only control passes --aux-mode, so every other
            # command is exactly that of the original grids.
            if ($arm.AuxMode -eq "category") { $trainArgs += @("--aux-mode", "category") }
        }

        if ($DryRun) {
            Write-Host ("  [plan] {0,-46} {1}" -f $runName, ($trainArgs[1..($trainArgs.Count-1)] -join " "))
            continue
        }

        if (-not (Test-Path $runDir)) { New-Item -ItemType Directory -Path $runDir -Force | Out-Null }

        # Metadata read by phase1/analyze_phase1.py
        $lambdaForMeta = 0.0
        if ($arm.Condition -ne "baseline") { $lambdaForMeta = $LAMBDA }
        [ordered]@{
            condition  = $arm.Condition
            lexicon_id = $arm.LexId
            data_frac  = $arm.Frac
            lambda     = $lambdaForMeta
            seed       = $seed
            max_steps  = $maxSteps
            git_commit = "$gitCommit"
            started    = (Get-Date -Format "yyyy-MM-ddTHH:mm:ss")
        } | ConvertTo-Json | Set-Content -Path (Join-Path $runDir "run_meta.json") -Encoding UTF8

        Write-Log "  START  $runName"
        $t0 = Get-Date
        & $PYTHON @trainArgs *> (Join-Path $runDir "train.log")
        $trainExit = $LASTEXITCODE
        $trainMin = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)

        if (-not (Test-Path $modelPath)) {
            Write-Log "  FAILED $runName : training (exit $trainExit, $trainMin min). See train.log"
            $failed++; continue
        }

        $t1 = Get-Date
        $evalArgs = @($PYTHON_VERSION, (Join-Path $PROJECT_ROOT "scripts\evaluate_zorro.py"),
                      "--model-path", $modelPath, "--output", $zorroOutput)
        & $PYTHON @evalArgs *> (Join-Path $runDir "eval.log")
        $evalMin = [math]::Round(((Get-Date) - $t1).TotalMinutes, 1)

        if (-not (Test-Path $zorroOutput)) {
            Write-Log "  FAILED $runName : evaluation ($evalMin min). See eval.log"
            $failed++; continue
        }

        $acc = (Get-Content $zorroOutput -Raw | ConvertFrom-Json).overall_accuracy
        Write-Log ("  DONE   {0} : overall {1}% (train {2} min, eval {3} min)" -f `
                   $runName, [math]::Round($acc * 100, 2), $trainMin, $evalMin)
        $done++

        if ($PruneCheckpoints) {
            Get-ChildItem -Path $runDir -Directory -Filter "checkpoint-*" |
                Remove-Item -Recurse -Force
        }
    }
}

if ($DryRun) {
    Write-Host "`nDry run only: $total runs planned, nothing executed." -ForegroundColor Yellow
} else {
    Write-Log "GRID FINISHED: done=$done skipped=$skipped failed=$failed of $total"
    Write-Host "`nNext: $PYTHON $PYTHON_VERSION phase1\analyze_phase1.py --results-dir results\phase1_direct --out results\phase1_direct\analysis.json"
}
