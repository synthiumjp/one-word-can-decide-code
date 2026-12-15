# Score the one-token term for the Study 1 role-permuted and category-only models (exploratory, for paper Table 6).
# Run from the project root in Windows PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\paper_checks\run_extra_one_token.ps1
$root = Split-Path $PSScriptRoot -Parent
$runs = Get-ChildItem (Join-Path $root "results\phase1_direct") -Directory |
    Where-Object { $_.Name -match '^50pct_(roleperm_lex410[123]|category_only)_lambda_0\.5_seed_21\d\d$' }
"Found $($runs.Count) runs (expect 32)"
foreach ($r in $runs) {
    $out = Join-Path $root "results\phase2\phase1_one_token\$($r.Name).json"
    if (Test-Path $out) { "skip $($r.Name)"; continue }
    py -3.12 (Join-Path $root "phase2\score_one_token.py") --run-dir $r.FullName --out $out
    if (Test-Path $out) { "ok   $($r.Name)" } else { "FAIL $($r.Name)" }
}
