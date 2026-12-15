# TOK runs (followup/PLAN_TOK_FROZEN.md): Study 2's baseline and two that/N doses under the WordPiece tokenizer,
# seeds 2101-2108, 24 runs. Same training and scoring as nudge/run_grid.ps1 except --baseline-tokenizer.
# One look: nothing here reads accuracies. Resumable: a run whose exposure_pairs.csv.gz exists is skipped.
$ErrorActionPreference = "Continue"
$Project = Split-Path -Parent $PSScriptRoot
Set-Location $Project
$OutRoot = Join-Path $Project "results\followup\TOK"
New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null
$Log = Join-Path $OutRoot "grid_log.txt"
function Write-Log([string]$m) { $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m"; Write-Host $line; Add-Content -Path $Log -Value $line -Encoding UTF8 }

$Data = Join-Path $Project "data\subsampled\childes_50pct\ao-childes.txt"
$Tok  = Join-Path $Project "followup\tokenizer_TOK"
$gitCommit = (git rev-parse HEAD) 2>$null
$dirty = (git status --porcelain -- nudge scripts exposure/score_pairs.py followup/tokenizer_TOK followup/PLAN_TOK_FROZEN.md followup/run_TOK.ps1) 2>$null
if ($dirty) { Write-Log "REFUSED: uncommitted changes to the training, scoring, tokenizer or plan files"; exit 1 }

$Arms = @(@{arm = "baseline"; spec = ""}, @{arm = "that_N_lambda_0.003"; spec = "that:0.003:N"}, @{arm = "that_N_lambda_-0.5"; spec = "that:-0.5:N"})
Write-Log "START 24 runs, commit $gitCommit"
foreach ($s in 2101..2108) {
  foreach ($cell in $Arms) {
    $name = "$($cell.arm)_seed_$s"
    $rd = Join-Path $OutRoot $name
    if (Test-Path (Join-Path $rd "exposure_pairs.csv.gz")) { Write-Log "SKIP $name"; continue }
    New-Item -ItemType Directory -Force -Path $rd | Out-Null
    $a = @("-3.12", "nudge\train_nudge.py", "--output-dir", "`"$rd`"", "--seed", "$s", "--max-steps", "50000",
           "--batch-size", "32", "--data-path", "`"$Data`"", "--baseline-tokenizer", "`"$Tok`"", "--save-steps", "10000",
           "--negative-loss", "unlikelihood")
    if ($cell.spec) { $a += @("--nudge-spec", "`"$($cell.spec)`"") }
    [ordered]@{ arm = $cell.arm; seed = $s; nudge_spec = $cell.spec; tokenizer = "followup/tokenizer_TOK"; negative_loss = "unlikelihood";
                git_commit = "$gitCommit"; started = (Get-Date -Format s) } |
        ConvertTo-Json | Set-Content (Join-Path $rd "run_meta.json") -Encoding UTF8
    $final = Join-Path $rd "final_model\model.safetensors"
    if (-not (Test-Path $final)) {
        Write-Log "START $name"; $t0 = Get-Date
        $p = Start-Process -FilePath "py" -ArgumentList $a -NoNewWindow -Wait -PassThru `
             -RedirectStandardOutput (Join-Path $rd "train.out.txt") -RedirectStandardError (Join-Path $rd "train.log")
        $min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
        if (-not (Test-Path $final)) { Write-Log "FAILED $name training (exit $($p.ExitCode), $min min)"; continue }
        Write-Log "TRAINED $name ($min min)"
    }
    # Guard added after deviation TOK1: the trained run must carry this arm's nudge spec.
    $got = (Get-Content (Join-Path $rd "config.json") -Raw | ConvertFrom-Json).nudge_spec
    if ("$got" -ne "$($cell.spec)") { Write-Log "FAILED $name nudge spec mismatch (config '$got', arm '$($cell.spec)')"; exit 1 }
    $z = Join-Path $rd "zorro_eval.json"
    if (-not (Test-Path $z)) {
        $p = Start-Process -FilePath "py" -ArgumentList @("-3.12", "scripts\evaluate_zorro.py", "--model-path", "`"$rd\final_model`"", "--output", "`"$z`"") `
             -NoNewWindow -Wait -PassThru -RedirectStandardOutput (Join-Path $rd "eval.out.txt") -RedirectStandardError (Join-Path $rd "eval.log")
        if (-not (Test-Path $z)) { Write-Log "FAILED $name zorro eval"; continue }
    }
    $p = Start-Process -FilePath "py" -ArgumentList @("-3.12", "exposure\score_pairs.py", "--run-dir", "`"$rd`"") `
         -NoNewWindow -Wait -PassThru -RedirectStandardOutput (Join-Path $rd "score.out.txt") -RedirectStandardError (Join-Path $rd "score.log")
    if (Test-Path (Join-Path $rd "exposure_pairs.csv.gz")) { Write-Log "SCORED $name" } else { Write-Log "FAILED $name exposure scoring" }
  }
}
Write-Log "FINISHED"
