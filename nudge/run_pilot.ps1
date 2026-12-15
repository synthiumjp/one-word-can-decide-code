# Nudge study pilot (nudge/PREREGISTRATION.md section 4): dose finding, excluded from all tests.
# Seed 9001, 50% AO-CHILDES, 50k steps; that/N at lambda in {-1, 0.25, 0.5, 1, 2, 4} plus a baseline (7 runs).
# The baseline is train_nudge.py with no nudge word (bit-identical to scripts/train_babyberta.py in
# nudge/tests/run_equivalence.py), so it can use --save-steps 10000.
# Each run: train -> scripts/evaluate_zorro.py -> exposure/score_pairs.py (writes exposure_tokens.npz, from
# which log p(that) at critical positions is read). Only log p(that) is inspected before freezing.
# Run in Windows PowerShell:
#   powershell -ExecutionPolicy Bypass -File <project>\nudge\run_pilot.ps1
# Resumable: a run whose exposure_pairs.csv.gz exists is skipped; partial steps are redone.
# -Lambdas overrides the that/N doses (pilot extension, 3 Dec: low doses after the first doses saturated).
# -NegLoss unlikelihood: negative doses use the bounded loss (train_nudge.py --negative-loss), run name that_N_ul_lambda_<l>.
# -Specs "name=word:lambda:ctx,..." adds multi-word runs (train_nudge.py --nudge-spec), e.g. pilot part 2.
param([string[]]$Lambdas = @("0.25", "0.5", "1", "2", "4", "-1"), [string]$NegLoss = "nll", [string[]]$Specs = @())
$ErrorActionPreference = "Continue"
$Project = Split-Path -Parent $PSScriptRoot
Set-Location $Project
$OutRoot = Join-Path $Project "results\nudge\pilot"
New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null
$Log = Join-Path $OutRoot "pilot_log.txt"
function Write-Log([string]$m) { $line = "[$(Get-Date -Format s)] $m"; Write-Host $line; Add-Content -Path $Log -Value $line -Encoding UTF8 }

$Seed = 9001
$Data = Join-Path $Project "data\subsampled\childes_50pct\ao-childes.txt"
$Tok  = Join-Path $Project "phase1\tokenizer"
$gitCommit = (git rev-parse HEAD) 2>$null
$Runs = [ordered]@{ "baseline" = $null }; $SpecOf = @{}
foreach ($sp in $Specs) { $k, $v = $sp -split "=", 2; $Runs[$k] = "spec"; $SpecOf[$k] = $v }
foreach ($l in $Lambdas) { $nm = $(if ($NegLoss -eq "unlikelihood" -and [double]$l -lt 0) { "that_N_ul_lambda_$l" } else { "that_N_lambda_$l" }); $Runs[$nm] = $l }

Write-Log "PILOT START: $($Runs.Count) runs, seed $Seed, commit $gitCommit"
foreach ($name in $Runs.Keys) {
    $rd = Join-Path $OutRoot "${name}_seed_$Seed"
    if (Test-Path (Join-Path $rd "exposure_pairs.csv.gz")) { Write-Log "SKIP   $name (done)"; continue }
    New-Item -ItemType Directory -Force -Path $rd | Out-Null
    $a = @("-3.12", "nudge\train_nudge.py", "--output-dir", "`"$rd`"", "--seed", "$Seed", "--max-steps", "50000",
           "--batch-size", "32", "--data-path", "`"$Data`"", "--baseline-tokenizer", "`"$Tok`"", "--save-steps", "10000")
    $l = $Runs[$name]
    if ($l -eq "spec") { $a += @("--nudge-spec", "`"$($SpecOf[$name])`"", "--negative-loss", $NegLoss) }
    elseif ($null -ne $l) { $a += @("--nudge-word", "that", "--nudge-context-category", "N", "--nudge-lambda", $l, "--negative-loss", $NegLoss) }
    $isSpec = ($l -eq "spec")
    [ordered]@{ arm = $name; seed = $Seed; nudge_word = $(if ($l -and -not $isSpec) { "that" } else { $null }); context = "N";
                lambda = $(if ($l -and -not $isSpec) { [double]$l } else { 0.0 }); nudge_spec = $SpecOf[$name]; negative_loss = $NegLoss; git_commit = "$gitCommit";
                started = (Get-Date -Format s) } | ConvertTo-Json | Set-Content (Join-Path $rd "run_meta.json") -Encoding UTF8
    $final = Join-Path $rd "final_model\model.safetensors"
    if (-not (Test-Path $final)) {
        Write-Log "TRAIN  $name"; $t0 = Get-Date
        $p = Start-Process -FilePath "py" -ArgumentList $a -NoNewWindow -Wait -PassThru `
             -RedirectStandardOutput (Join-Path $rd "train.out.txt") -RedirectStandardError (Join-Path $rd "train.log")
        $min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
        if (-not (Test-Path $final)) { Write-Log "FAILED $name training (exit $($p.ExitCode), $min min)"; continue }
        Write-Log "       trained in $min min"
    }
    $z = Join-Path $rd "zorro_eval.json"
    if (-not (Test-Path $z)) {
        $p = Start-Process -FilePath "py" -ArgumentList @("-3.12", "scripts\evaluate_zorro.py", "--model-path", "`"$rd\final_model`"", "--output", "`"$z`"") `
             -NoNewWindow -Wait -PassThru -RedirectStandardOutput (Join-Path $rd "eval.out.txt") -RedirectStandardError (Join-Path $rd "eval.log")
        if (-not (Test-Path $z)) { Write-Log "FAILED $name zorro eval"; continue }
    }
    $p = Start-Process -FilePath "py" -ArgumentList @("-3.12", "exposure\score_pairs.py", "--run-dir", "`"$rd`"") `
         -NoNewWindow -Wait -PassThru -RedirectStandardOutput (Join-Path $rd "score.out.txt") -RedirectStandardError (Join-Path $rd "score.log")
    if (Test-Path (Join-Path $rd "exposure_pairs.csv.gz")) { Write-Log "DONE   $name" } else { Write-Log "FAILED $name exposure scoring" }
}
Write-Log "PILOT FINISHED"
