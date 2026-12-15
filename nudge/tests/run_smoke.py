"""GPU smoke test: 200 steps, --nudge-word that --nudge-lambda 1.0, context N, plus a lambda=0 reference
(statistics only) to compare the log p(that) trajectory.  Run: py -3.12 nudge\\tests\\run_smoke.py [scratch_dir]"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
import time
scratch = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir()) / f"nudge_smoke_{time.strftime('%Y%m%d_%H%M%S')}"
common = ["--seed", "2101", "--max-steps", "200", "--batch-size", "32",
          "--data-path", str(ROOT / "data/subsampled/childes_25pct/ao-childes.txt"),
          "--baseline-tokenizer", str(ROOT / "phase1/tokenizer"),
          "--nudge-word", "that", "--nudge-context-category", "N"]
logs = {}
for name, lam in (("smoke_l1", "1.0"), ("smoke_l0", "0")):
    out = scratch / name
    if True:
        subprocess.run([sys.executable, str(ROOT / "nudge/train_nudge.py"), "--nudge-lambda", lam,
                        "--output-dir", str(out), *common], capture_output=True, text=True)
    logs[name] = json.load(open(out / "training_log.json"))
for n, L in logs.items():
    print(n)
    for k in ("train_losses", "mlm_losses", "aux_nll", "n_eligible", "mean_logp_w"):
        print(f"  {k:12s}", [round(x, 4) for x in L[k]])
