Set-Location '<repo>'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
py -3.12 exposure\external\run_generality.py --families PP FM ST FM100 2>&1 | Out-File -Encoding utf8 results\exposure\external\generality\run_stdout2.txt
