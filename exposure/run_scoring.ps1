# Step 2 of phase 4: score every 50%-data model on the exposure item set (exposure/items.json).
# Order: Study 1 (72 models) first, then Study 2 (112). Use -Study1Only to stop after Study 1.
# Run in Windows PowerShell:
#   powershell -ExecutionPolicy Bypass -File <project>\exposure\run_scoring.ps1 [-Study1Only]
# Resumable: runs with exposure_pairs.csv.gz are skipped. Success = that file exists afterwards.
param([switch]$Study1Only)
$ErrorActionPreference = "Continue"
$Project = Split-Path -Parent $PSScriptRoot
Set-Location $Project
$LogDir = Join-Path $Project "results\exposure"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir "scoring_log.txt"
$TmpDir = Join-Path $env:TEMP "phase4_logs"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
function Write-Log([string]$m) { $line = "[$(Get-Date -Format s)] $m"; Write-Host $line; Add-Content -Path $Log -Value $line -Encoding UTF8 }
function Run-Py([string[]]$PyArgs, [string]$Name) {
    $out = Join-Path $TmpDir "$Name.score.out.txt"; $err = Join-Path $TmpDir "$Name.score.err.txt"
    $p = Start-Process -FilePath "py" -ArgumentList (@("-3.12") + $PyArgs) -NoNewWindow -Wait -PassThru `
         -RedirectStandardOutput $out -RedirectStandardError $err
    return $p.ExitCode
}
$dirs = @(Get-ChildItem -Directory (Join-Path $Project "results\phase1_direct") -Filter "50pct_*")
if (-not $Study1Only) { $dirs += @(Get-ChildItem -Directory (Join-Path $Project "results\phase2") -Filter "50pct_*") }
$todo = @($dirs | Where-Object { (Test-Path (Join-Path $_.FullName "final_model")) -and -not (Test-Path (Join-Path $_.FullName "exposure_pairs.csv.gz")) })
Write-Log "SCORING: $($dirs.Count) run dirs (expect 72 Study 1, 184 total), $($todo.Count) to score"
$i = 0
foreach ($d in $todo) {
    $i++
    Run-Py @("exposure\score_pairs.py", "--run-dir", "`"$($d.FullName)`"") $d.Name | Out-Null
    if (Test-Path (Join-Path $d.FullName "exposure_pairs.csv.gz")) { Write-Log "($i/$($todo.Count)) DONE   $($d.Name)" }
    else { Write-Log "($i/$($todo.Count)) FAILED $($d.Name); see $TmpDir\$($d.Name).score.err.txt" }
}
Write-Log "SCORING FINISHED"
