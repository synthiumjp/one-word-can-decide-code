# Step 1 of phase 4 (assay check): run the phase-3 probes on the Study 1 models trained on 25% data,
# so the dependency measure can be compared between 25% and 50% data (does it rise with data?).
# Run in Windows PowerShell:
#   powershell -ExecutionPolicy Bypass -File <project>\exposure\run_probe_25.ps1
# Resumable: runs with probe.json are skipped. Success = probe.json exists afterwards.
$ErrorActionPreference = "Continue"
$Project = Split-Path -Parent $PSScriptRoot
Set-Location $Project
$LogDir = Join-Path $Project "results\exposure"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir "probe25_log.txt"
$TmpDir = Join-Path $env:TEMP "phase4_logs"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
function Write-Log([string]$m) { $line = "[$(Get-Date -Format s)] $m"; Write-Host $line; Add-Content -Path $Log -Value $line -Encoding UTF8 }
function Run-Py([string[]]$PyArgs, [string]$Name) {
    $out = Join-Path $TmpDir "$Name.out.txt"; $err = Join-Path $TmpDir "$Name.err.txt"
    $p = Start-Process -FilePath "py" -ArgumentList (@("-3.12") + $PyArgs) -NoNewWindow -Wait -PassThru `
         -RedirectStandardOutput $out -RedirectStandardError $err
    return $p.ExitCode
}
$dirs = @(Get-ChildItem -Directory (Join-Path $Project "results\phase1_direct") -Filter "25pct_*")
$todo = @($dirs | Where-Object { (Test-Path (Join-Path $_.FullName "final_model")) -and -not (Test-Path (Join-Path $_.FullName "probe.json")) })
$missing = @($dirs | Where-Object { -not (Test-Path (Join-Path $_.FullName "final_model")) })
Write-Log "PROBE25: $($dirs.Count) run dirs (expect 40), $($todo.Count) to score, $($missing.Count) without final_model"
foreach ($m in $missing) { Write-Log "  NO MODEL $($m.Name)" }
$i = 0
foreach ($d in $todo) {
    $i++
    Run-Py @("phase3_probe\probe.py", "--run-dir", "`"$($d.FullName)`"") $d.Name | Out-Null
    if (Test-Path (Join-Path $d.FullName "probe.json")) { Write-Log "($i/$($todo.Count)) DONE   $($d.Name)" }
    else { Write-Log "($i/$($todo.Count)) FAILED $($d.Name); see $TmpDir\$($d.Name).err.txt" }
}
Write-Log "PROBE25 FINISHED"
