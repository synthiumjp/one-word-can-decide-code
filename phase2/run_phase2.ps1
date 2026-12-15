# ==============================================================================
# phase2/run_phase2.ps1
# Phase 2 (see phase2/PREREGISTRATION.md)
#
# Stage 1 (default): corrected unary scoring, 50% data, lambda 0.5,
#          seeds 2101-2108 x { real lexicon, 3 random lexicons }            = 32 runs
#          Before the grid, the 40 Phase 1A comparator runs (50% data:
#          baseline, real, random) are scored for the one-token term.
# Stage 2 (-Stage2): seeds 2101-2120 x { T: "that"->Comp, W: "what"->Pro,
#          P: "it"->Comp, R: unmodified real lexicon }                      = 80 runs
#          The scoring mode is read from results\phase2\stage1_decision.json,
#          which phase2\analyze_phase2.py --stage 1 writes. It is never typed
#          for a real run. For a dry run made before stage 1 has finished, pass
#          -AssumeMode correct (or legacy); it is ignored unless -DryRun is set.
#
# Every setting other than the lexicon and the unary mode is that of
# phase1\run_phase1_direct.ps1.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\phase2\run_phase2.ps1 -DryRun
#   powershell -ExecutionPolicy Bypass -File .\phase2\run_phase2.ps1
#   powershell -ExecutionPolicy Bypass -File .\phase2\run_phase2.ps1 -Stage2 -DryRun -AssumeMode correct
#   powershell -ExecutionPolicy Bypass -File .\phase2\run_phase2.ps1 -Stage2
#   -PruneCheckpoints  deletes a run's checkpoint-* folders once it is scored
# Resume-safe: a run whose one_token.json exists is skipped.
# ==============================================================================

param(
    [switch]$DryRun,
    [switch]$PruneCheckpoints,
    [switch]$Stage2,
    [string]$AssumeMode = ""
)

# ROCm/HIP writes benign warnings to stderr; "Stop" would abort on them.
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"

# --- Configuration (frozen by the pre-registration; do not edit after filing) ---
$PYTHON         = "py"
$PYTHON_VERSION = "-3.12"
$PROJECT_ROOT   = "<repo>"

$SEEDS_STAGE1      = @(2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108)
$SEEDS_STAGE2      = @(2101, 2102, 2103, 2104, 2105, 2106, 2107, 2108, 2109, 2110,
                       2111, 2112, 2113, 2114, 2115, 2116, 2117, 2118, 2119, 2120)
$LAMBDA            = 0.5
$BATCH_SIZE        = 32
$GRAMMAR_EVERY_N   = 4
$MAX_GRAMMAR_WORDS = 12
$MAX_STEPS         = 50000
$DATA_FILE         = Join-Path $PROJECT_ROOT "data\subsampled\childes_50pct\ao-childes.txt"

$TOKENIZER_DIR = Join-Path $PROJECT_ROOT "phase1\tokenizer"
$TOKENIZER_MD5 = "c204eec1890da2004c382ddc0d90997c"

$RESULTS_DIR   = Join-Path $PROJECT_ROOT "results\phase2"
$PHASE1_DIR    = Join-Path $PROJECT_ROOT "results\phase1_direct"
$P1_TOKEN_DIR  = Join-Path $RESULTS_DIR "phase1_one_token"
$DECISION_FILE = Join-Path $RESULTS_DIR "stage1_decision.json"
$LOG_FILE      = Join-Path $RESULTS_DIR "grid_log.txt"

$LEX_REAL = "data\lexicon\lexicon.json"
$LEX_RANDOM = @{
    "99"    = "data\lexicon\lexicon_random.json"
    "2026"  = "data\lexicon\lexicon_random_additionpermutation2026.json"
    "31415" = "data\lexicon\lexicon_random_additionpermutation31415.json"
}
$LEX_ONE_WORD = @{
    "that_comp" = "data\lexicon\lexicon_that_comp.json"
    "what_pro"  = "data\lexicon\lexicon_what_pro.json"
    "it_comp"   = "data\lexicon\lexicon_it_comp.json"
}

function New-Arm {
    param([string]$Arm, [string]$LexId, [string]$Lexicon, [string]$UnaryMode, [string]$RunPrefix, [int]$FirstSeed)
    return @{ Arm = $Arm; LexId = $LexId; Lexicon = $Lexicon; UnaryMode = $UnaryMode;
              RunPrefix = $RunPrefix; FirstSeed = $FirstSeed }
}

if ($Stage2) {
    if (Test-Path $DECISION_FILE) {
        $MODE = (Get-Content $DECISION_FILE -Raw | ConvertFrom-Json).stage2_unary_mode
        if ($AssumeMode -and ($AssumeMode -ne $MODE)) {
            Write-Host "Note: -AssumeMode $AssumeMode ignored; stage1_decision.json says $MODE." -ForegroundColor Yellow
        }
    } elseif ($DryRun -and $AssumeMode) {
        $MODE = $AssumeMode
        Write-Host "Dry run with ASSUMED mode $MODE (no stage1_decision.json yet)." -ForegroundColor Yellow
    } else {
        Write-Host "stage1_decision.json not found. Finish stage 1 and run:" -ForegroundColor Red
        Write-Host "  $PYTHON $PYTHON_VERSION phase2\analyze_phase2.py --stage 1"
        Write-Host "(For a dry run before then: -Stage2 -DryRun -AssumeMode correct)"
        exit 1
    }
    if (($MODE -ne "correct") -and ($MODE -ne "legacy")) {
        Write-Host "No valid unary mode (got '$MODE'); expected correct or legacy." -ForegroundColor Red
        exit 1
    }
    $SEEDS = $SEEDS_STAGE2
    $STAGE = 2
    $ARMS = @()
    $ARMS += New-Arm "T" "that_comp" $LEX_ONE_WORD["that_comp"] $MODE "50pct_T_that_comp_$MODE" 2101
    $ARMS += New-Arm "W" "what_pro"  $LEX_ONE_WORD["what_pro"]  $MODE "50pct_W_what_pro_$MODE"  2101
    $ARMS += New-Arm "P" "it_comp"   $LEX_ONE_WORD["it_comp"]   $MODE "50pct_P_it_comp_$MODE"   2101
    $ARMS += New-Arm "R" "real"      $LEX_REAL                  $MODE "50pct_R_real_$MODE"      2101
    $stageLabel = "STAGE 2 (unary mode: $MODE)"
} else {
    $SEEDS = $SEEDS_STAGE1
    $STAGE = 1
    $ARMS = @()
    $ARMS += New-Arm "real_fixed" "real" $LEX_REAL "correct" "50pct_real_fixed" 2101
    foreach ($id in @("99", "2026", "31415")) {
        $ARMS += New-Arm "random_fixed" $id $LEX_RANDOM[$id] "correct" "50pct_random_fixed_lex$id" 2101
    }
    $stageLabel = "STAGE 1"
}

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Write-Host $line
    if (-not $DryRun) { Add-Content -Path $LOG_FILE -Value $line }
}

# --- Preflight ---
Write-Host "`n=== PREFLIGHT ($stageLabel) ===" -ForegroundColor Cyan
$ok = $true
$required = @((Join-Path $TOKENIZER_DIR "tokenizer.json"),
              (Join-Path $PROJECT_ROOT "scripts\train_constrained.py"),
              (Join-Path $PROJECT_ROOT "scripts\evaluate_zorro.py"),
              (Join-Path $PROJECT_ROOT "phase2\score_one_token.py"),
              (Join-Path $PROJECT_ROOT "phase2\make_one_word_lexicons.py"),
              $DATA_FILE, $PHASE1_DIR)
foreach ($arm in $ARMS) { $required += (Join-Path $PROJECT_ROOT $arm.Lexicon) }
foreach ($path in ($required | Select-Object -Unique)) {
    if (Test-Path $path) { Write-Host "  [OK]   $path" -ForegroundColor Green }
    else { Write-Host "  [FAIL] missing: $path" -ForegroundColor Red; $ok = $false }
}
if ($ok) {
    $hash = (Get-FileHash -Path (Join-Path $TOKENIZER_DIR "tokenizer.json") -Algorithm MD5).Hash.ToLower()
    if ($hash -eq $TOKENIZER_MD5) { Write-Host "  [OK]   tokenizer matches the original ($hash)" -ForegroundColor Green }
    else { Write-Host "  [FAIL] tokenizer md5 $hash, expected $TOKENIZER_MD5" -ForegroundColor Red; $ok = $false }
}
if ($ok) {
    & $PYTHON $PYTHON_VERSION (Join-Path $PROJECT_ROOT "phase2\make_one_word_lexicons.py") --check
    if ($LASTEXITCODE -ne 0) { Write-Host "  [FAIL] one-word lexicon check" -ForegroundColor Red; $ok = $false }
}
if (-not $ok) { exit 1 }

$gitCommit = (& git -C $PROJECT_ROOT rev-parse HEAD 2>$null)
if (-not $gitCommit) { $gitCommit = "unknown" }

if (-not $DryRun) {
    if (-not (Test-Path $RESULTS_DIR))  { New-Item -ItemType Directory -Path $RESULTS_DIR -Force | Out-Null }
    if (-not (Test-Path $P1_TOKEN_DIR)) { New-Item -ItemType Directory -Path $P1_TOKEN_DIR -Force | Out-Null }
}

# --- One-token scores for the Phase 1A comparator runs (50% data) ---
$comparators = @()
foreach ($seed in $SEEDS_STAGE1) {
    $comparators += "50pct_baseline_seed_$seed"
    $comparators += "50pct_real_lambda_${LAMBDA}_seed_$seed"
    foreach ($id in @("99", "2026", "31415")) {
        $comparators += "50pct_random_lex${id}_lambda_${LAMBDA}_seed_$seed"
    }
}
$toScore = @()
foreach ($name in $comparators) {
    $src = Join-Path $PHASE1_DIR $name
    if (-not (Test-Path (Join-Path $src "final_model"))) {
        Write-Host "  [FAIL] Phase 1A run missing its final_model: $src" -ForegroundColor Red; $ok = $false
    } elseif (-not (Test-Path (Join-Path $P1_TOKEN_DIR "$name.json"))) { $toScore += $name }
}
if (-not $ok) { exit 1 }
if ($DryRun) {
    Write-Host ("  [plan] score {0} Phase 1A comparator runs for the one-token term" -f $toScore.Count)
} else {
    foreach ($name in $toScore) {
        $p1Args = @($PYTHON_VERSION, (Join-Path $PROJECT_ROOT "phase2\score_one_token.py"),
                    "--run-dir", (Join-Path $PHASE1_DIR $name),
                    "--out", (Join-Path $P1_TOKEN_DIR "$name.json"))
        & $PYTHON @p1Args *> (Join-Path $P1_TOKEN_DIR "$name.log")
        if (-not (Test-Path (Join-Path $P1_TOKEN_DIR "$name.json"))) {
            Write-Log "  FAILED scoring Phase 1A run $name. See $name.log in phase1_one_token"
            exit 1
        }
    }
    if ($toScore.Count -gt 0) { Write-Log ("Scored {0} Phase 1A comparator runs" -f $toScore.Count) }
}

$total = 0
foreach ($seed in $SEEDS) { foreach ($arm in $ARMS) { if ($seed -ge $arm.FirstSeed) { $total++ } } }
$done = 0; $skipped = 0; $failed = 0
Write-Log "PHASE 2 $stageLabel GRID: $total runs | lambda=$LAMBDA | commit=$gitCommit"

foreach ($seed in $SEEDS) {
    foreach ($arm in $ARMS) {
        if ($seed -lt $arm.FirstSeed) { continue }
        $runName     = "$($arm.RunPrefix)_seed_$seed"
        $runDir      = Join-Path $RESULTS_DIR $runName
        $zorroOutput = Join-Path $runDir "zorro_eval.json"
        $tokenOutput = Join-Path $runDir "one_token.json"
        $modelPath   = Join-Path $runDir "final_model"

        if (Test-Path $tokenOutput) { $skipped++; continue }

        # A run that has already failed twice is excluded (registration, section 8).
        $nFail = 0
        if (Test-Path $LOG_FILE) {
            $nFail = @(Select-String -Path $LOG_FILE -SimpleMatch "FAILED $runName :").Count
        }
        if ($nFail -ge 2) {
            if ($DryRun) { Write-Host "  [plan] $runName : failed twice, excluded" }
            else { Write-Host "  EXCLUDED $runName (failed twice; add it to excluded_runs.txt)" -ForegroundColor Yellow }
            $failed++; continue
        }

        $trainArgs = @(
            $PYTHON_VERSION, (Join-Path $PROJECT_ROOT "scripts\train_constrained.py"),
            "--output-dir", $runDir,
            "--seed", $seed,
            "--lambda-constraint", $LAMBDA,
            "--lexicon-path", (Join-Path $PROJECT_ROOT $arm.Lexicon),
            "--max-steps", $MAX_STEPS,
            "--data-path", $DATA_FILE,
            "--batch-size", $BATCH_SIZE,
            "--grammar-every-n-steps", $GRAMMAR_EVERY_N,
            "--max-grammar-words", $MAX_GRAMMAR_WORDS,
            "--save-steps", "10000",
            "--baseline-tokenizer", $TOKENIZER_DIR,
            "--unary-mode", $arm.UnaryMode
        )

        if ($DryRun) {
            Write-Host ("  [plan] {0,-44} {1}" -f $runName, ($trainArgs[1..($trainArgs.Count-1)] -join " "))
            continue
        }

        if (-not (Test-Path $runDir)) { New-Item -ItemType Directory -Path $runDir -Force | Out-Null }

        # A run that was trained and evaluated but not yet scored is only scored.
        # Anything less complete is trained again from step zero; a final_model left
        # by an interrupted or failed attempt is removed first so it can never be evaluated.
        $needsTraining = -not ((Test-Path $modelPath) -and (Test-Path $zorroOutput))
        $trainMin = 0; $evalMin = 0

        if ($needsTraining) {
            if (Test-Path $modelPath)   { Remove-Item -Path $modelPath -Recurse -Force }
            if (Test-Path $zorroOutput) { Remove-Item -Path $zorroOutput -Force }

            # Metadata read by phase2/analyze_phase2.py
            [ordered]@{
                arm        = $arm.Arm
                lexicon_id = $arm.LexId
                unary_mode = $arm.UnaryMode
                stage      = $STAGE
                data_frac  = 50
                lambda     = $LAMBDA
                seed       = $seed
                max_steps  = $MAX_STEPS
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
        }

        $scoreArgs = @($PYTHON_VERSION, (Join-Path $PROJECT_ROOT "phase2\score_one_token.py"),
                       "--run-dir", $runDir)
        & $PYTHON @scoreArgs *> (Join-Path $runDir "one_token.log")
        if (-not (Test-Path $tokenOutput)) {
            Write-Log "  FAILED $runName : one-token scoring. See one_token.log"
            $failed++; continue
        }

        $acc  = (Get-Content $zorroOutput -Raw | ConvertFrom-Json).overall_accuracy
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
    Write-Host "`nNext: $PYTHON $PYTHON_VERSION phase2\analyze_phase2.py --stage $STAGE"
}
