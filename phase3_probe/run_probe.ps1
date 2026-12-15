# Score every 50%-data model from Study 1 and Study 2 on the exploratory probes.
# Run in Windows PowerShell (from any folder):
#   powershell -ExecutionPolicy Bypass -File <project>\phase3_probe\run_probe.ps1
# Read-only for models. Resumable: a run whose probe.json exists is skipped.
# Success is judged by probe.json existing afterwards, not by exit codes.
# Per-run console output goes to $env:TEMP, not to the WSL share.
$ErrorActionPreference = "Continue"
$Project = Split-Path -Parent $PSScriptRoot
Set-Location $Project
$LogDir = Join-Path $Project "results\phase3_probe"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir "probe_log.txt"
$TmpDir = Join-Path $env:TEMP "phase3_probe_logs"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
function Write-Log([string]$m) { $line = "[$(Get-Date -Format s)] $m"; Write-Host $line; Add-Content -Path $Log -Value $line -Encoding UTF8 }

function Run-Py([string[]]$PyArgs, [string]$Name) {
    $out = Join-Path $TmpDir "$Name.out.txt"; $err = Join-Path $TmpDir "$Name.err.txt"
    $p = Start-Process -FilePath "py" -ArgumentList (@("-3.12") + $PyArgs) -NoNewWindow -Wait -PassThru `
         -RedirectStandardOutput $out -RedirectStandardError $err
    return $p.ExitCode
}

$Items = Join-Path $PSScriptRoot "items.json"
if (-not (Test-Path $Items)) {
    Run-Py @("phase3_probe\make_items.py") "make_items" | Out-Null
    if (-not (Test-Path $Items)) { Write-Log "make_items failed; see $TmpDir\make_items.err.txt"; exit 1 }
}

$dirs = @(Get-ChildItem -Directory (Join-Path $Project "results\phase1_direct") -Filter "50pct_*") +
        @(Get-ChildItem -Directory (Join-Path $Project "results\phase2") -Filter "50pct_*")
$todo = @($dirs | Where-Object { (Test-Path (Join-Path $_.FullName "final_model")) -and -not (Test-Path (Join-Path $_.FullName "probe.json")) })
$missing = @($dirs | Where-Object { -not (Test-Path (Join-Path $_.FullName "final_model")) })
Write-Log "PROBE: $($dirs.Count) run dirs, $($todo.Count) to score, $($missing.Count) without final_model"
foreach ($m in $missing) { Write-Log "  NO MODEL $($m.Name)" }

$i = 0
foreach ($d in $todo) {
    $i++
    Run-Py @("phase3_probe\probe.py", "--run-dir", "`"$($d.FullName)`"") $d.Name | Out-Null
    if (Test-Path (Join-Path $d.FullName "probe.json")) { Write-Log "($i/$($todo.Count)) DONE   $($d.Name)" }
    else { Write-Log "($i/$($todo.Count)) FAILED $($d.Name); see $TmpDir\$($d.Name).err.txt" }
}
Write-Log "PROBE FINISHED"
