# Nudge study confirmatory grid (nudge/PREREGISTRATION.md section 5): 96 runs from nudge/grid_manifest.csv
# (written by nudge/make_grid.py). 50% AO-CHILDES, phase1\tokenizer, 50k steps, batch 32, negative lambdas with the
# unlikelihood loss. Each run: train -> scripts/evaluate_zorro.py -> exposure/score_pairs.py.
# One look: nothing here reads accuracies; the analysis runs once the whole grid is complete.
# Run in Windows PowerShell:
#   powershell -ExecutionPolicy Bypass -File <project>\nudge\run_grid.ps1
# Resumable: a run whose exposure_pairs.csv.gz exists is skipped; partial steps are redone. A crashed run is
# rerun with the same seed (section 7) by starting the script again.
$ErrorActionPreference = "Continue"
$Project = Split-Path -Parent $PSScriptRoot
Set-Location $Project
$OutRoot = Join-Path $Project "results\nudge\grid"
New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null
$Log = Join-Path $OutRoot "grid_log.txt"
function Write-Log([string]$m) { $line = "[$(Get-Date -Format s)] $m"; Write-Host $line; Add-Content -Path $Log -Value $line -Encoding UTF8 }

$Data = Join-Path $Project "data\subsampled\childes_50pct\ao-childes.txt"
$Tok  = Join-Path $Project "phase1\tokenizer"
$gitCommit = (git rev-parse HEAD) 2>$null
$dirty = (git status --porcelain -- nudge scripts exposure/score_pairs.py) 2>$null
if ($dirty) { Write-Log "REFUSED: uncommitted changes under nudge/, scripts/ or exposure/score_pairs.py"; exit 1 }
$Rows = Import-Csv (Join-Path $Project "nudge\grid_manifest.csv")

Write-Log "GRID START: $($Rows.Count) runs, commit $gitCommit"
foreach ($r in $Rows) {
    $name = $r.run
    $rd = Join-Path $OutRoot $name
    if (Test-Path (Join-Path $rd "exposure_pairs.csv.gz")) { Write-Log "SKIP   $name (done)"; continue }
    New-Item -ItemType Directory -Force -Path $rd | Out-Null
    $a = @("-3.12", "nudge\train_nudge.py", "--output-dir", "`"$rd`"", "--seed", "$($r.seed)", "--max-steps", "50000",
           "--batch-size", "32", "--data-path", "`"$Data`"", "--baseline-tokenizer", "`"$Tok`"", "--save-steps", "10000",
           "--negative-loss", "unlikelihood")
    if ($r.spec) { $a += @("--nudge-spec", "`"$($r.spec)`"") }
    [ordered]@{ arm = $r.arm; seed = [int]$r.seed; nudge_spec = $r.spec; negative_loss = "unlikelihood";
                git_commit = "$gitCommit"; started = (Get-Date -Format s) } |
        ConvertTo-Json | Set-Content (Join-Path $rd "run_meta.json") -Encoding UTF8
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
Write-Log "GRID FINISHED"
