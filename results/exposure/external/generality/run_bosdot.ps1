Set-Location '<repo>'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
New-Item -ItemType Directory -Force -Path results\exposure\external\generality_bosdot | Out-Null
py -3.12 exposure\external\run_generality.py --bosdot --families FM 2>&1 | Out-File -Encoding utf8 results\exposure\external\generality_bosdot\run_stdout.txt
New-Item -ItemType Directory -Force -Path results\exposure\external\generality\exploratory | Out-Null
py -3.12 exposure\external\generality_exploratory.py 2>&1 | Out-File -Encoding utf8 results\exposure\external\generality\exploratory\exploratory_stdout.txt
