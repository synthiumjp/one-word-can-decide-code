# Step 1c of phase 4 (exposure/PLAN_step1c.md): exposure items on training checkpoints of the 8 Study 1
# baseline runs at 50% data. Run in Windows PowerShell:
#   powershell -ExecutionPolicy Bypass -File <project>\exposure\run_score_checkpoints.ps1
# Resumable: existing outputs are skipped. Success = the output json exists afterwards.
$ErrorActionPreference = "Continue"
$Project = Split-Path -Parent $PSScriptRoot
Set-Location $Project
$LogDir = Join-Path $Project "results\exposure"
$OutDir = Join-Path $LogDir "checkpoint_scores"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$Log = Join-Path $LogDir "checkpoint_scores_log.txt"
$TmpDir = Join-Path $env:TEMP "phase4_logs"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
function Write-Log([string]$m) { $line = "[$(Get-Date -Format s)] $m"; Write-Host $line; Add-Content -Path $Log -Value $line -Encoding UTF8 }
$Steps = @(1000, 2000, 5000, 10000, 20000, 30000, 40000, 50000)
$jobs = @()
foreach ($s in 2101..2108) { foreach ($st in $Steps) { $jobs += ,@("50pct_baseline_seed_$s", $st) } }
Write-Log "CKPT-SCORING: $($jobs.Count) checkpoints (expect 64)"
$i = 0
foreach ($j in $jobs) {
    $i++; $run = $j[0]; $st = $j[1]
    $out = Join-Path $OutDir "${run}__step$st.csv.gz"
    if (Test-Path $out) { continue }
    $rd = Join-Path $Project "results\phase1_direct\$run"
    $name = "${run}__step$st"
    $p = Start-Process -FilePath "py" -ArgumentList @("-3.12", "exposure\score_checkpoints.py", "--run-dir", "`"$rd`"", "--step", "$st") `
         -NoNewWindow -Wait -PassThru -RedirectStandardOutput (Join-Path $TmpDir "$name.out.txt") -RedirectStandardError (Join-Path $TmpDir "$name.err.txt")
    if (Test-Path $out) { Write-Log "($i/$($jobs.Count)) DONE   $name" }
    else { Write-Log "($i/$($jobs.Count)) FAILED $name; see $TmpDir\$name.err.txt" }
}
Write-Log "CKPT-SCORING FINISHED"
