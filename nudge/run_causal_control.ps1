# Causal positive control (exposure/external/CAUSAL_CONTROL_PLAN.md): 16 runs from nudge/causal_manifest.csv.
# Each run: nudge/train_nudge_causal.py -> exposure/external/score_external.py --causal. Resumable like run_grid.ps1.
$ErrorActionPreference = "Continue"
$Project = Split-Path -Parent $PSScriptRoot
Set-Location $Project
$OutRoot = Join-Path $Project "results\nudge\causal"
New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null
$Log = Join-Path $OutRoot "causal_log.txt"
function Write-Log([string]$m) { $line = "[$(Get-Date -Format s)] $m"; Write-Host $line; Add-Content -Path $Log -Value $line -Encoding UTF8 }
$Data = Join-Path $Project "data\subsampled\childes_50pct\ao-childes.txt"
$Tok  = Join-Path $Project "phase1\tokenizer"
$gitCommit = (git rev-parse HEAD) 2>$null
$dirty = (git status --porcelain -- nudge scripts exposure/external/score_external.py) 2>$null
if ($dirty) { Write-Log "REFUSED: uncommitted changes under nudge/, scripts/ or score_external.py"; exit 1 }
$Rows = Import-Csv (Join-Path $Project "nudge\causal_manifest.csv")
Write-Log "CAUSAL START: $($Rows.Count) runs, commit $gitCommit"
foreach ($r in $Rows) {
    $name = $r.run
    $rd = Join-Path $OutRoot $name
    if (Test-Path (Join-Path $rd "exposure_pairs.csv.gz")) { Write-Log "SKIP   $name (done)"; continue }
    New-Item -ItemType Directory -Force -Path $rd | Out-Null
    $a = @("-3.12", "nudge\train_nudge_causal.py", "--output-dir", "`"$rd`"", "--seed", "$($r.seed)", "--max-steps", "50000",
           "--batch-size", "32", "--data-path", "`"$Data`"", "--baseline-tokenizer", "`"$Tok`"", "--save-steps", "10000",
           "--negative-loss", "unlikelihood")
    if ($r.spec) { $a += @("--nudge-spec", "`"$($r.spec)`"") }
    [ordered]@{ arm = $r.arm; seed = [int]$r.seed; nudge_spec = $r.spec; negative_loss = "unlikelihood"; model = "causal GPT-2";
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
    $p = Start-Process -FilePath "py" -ArgumentList @("-3.12", "exposure\external\score_external.py", "--causal", "--model-dir", "`"$rd\final_model`"",
         "--name", $name, "--out-root", "`"$OutRoot`"", "--device", "cuda") `
         -NoNewWindow -Wait -PassThru -RedirectStandardOutput (Join-Path $rd "score.out.txt") -RedirectStandardError (Join-Path $rd "score.log")
    if (Test-Path (Join-Path $rd "exposure_pairs.csv.gz")) { Write-Log "DONE   $name" } else { Write-Log "FAILED $name scoring" }
}
Write-Log "CAUSAL FINISHED"
