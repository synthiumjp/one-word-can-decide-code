"""GPU equivalence test: baseline vs nudge --nudge-lambda 0 vs --insert-rate 0 (200 steps, seed 2101,
Study 1 25% data + tokenizer).  Run with Windows python from the project root:
    py -3.12 nudge\\tests\\run_equivalence.py [scratch_parent_dir]
Prints max |weight difference| for every pair; also baseline-vs-baseline (run-to-run determinism)."""
import os, json, math, subprocess, sys, tempfile, itertools
from pathlib import Path
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
import time
# always a fresh timestamped scratch dir: stale outputs can never be reused
scratch = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir()) / f"nudge_test_{time.strftime('%Y%m%d_%H%M%S')}"
STEPS = "200"
# Data/tokenizer/lexicon are not in git; override via env vars when running from a worktree.
DATA = os.environ.get("NUDGE_DATA", str(ROOT / "data/subsampled/childes_25pct/ao-childes.txt"))
TOK = os.environ.get("NUDGE_TOKENIZER", str(ROOT / "phase1/tokenizer"))
LEXI = os.environ.get("NUDGE_LEXICON")   # default: train_nudge.py's own default
common = ["--seed", "2101", "--max-steps", STEPS, "--batch-size", "32",
          "--data-path", DATA, "--baseline-tokenizer", TOK]
base = str(ROOT / "scripts/train_babyberta.py")
nudge = str(ROOT / "nudge/train_nudge.py")
runs = {
    "base_A": [base],
    "base_B": [base],
    "nudge_l0_N": [nudge, "--nudge-word", "that", "--nudge-context-category", "N", "--nudge-lambda", "0"],
    "nudge_l0_ANY": [nudge, "--nudge-word", "that", "--nudge-context-category", "ANY", "--nudge-lambda", "0"],
    "insert_r0": [nudge, "--insert-word", "that", "--insert-after-category", "N", "--insert-rate", "0"],
    "nudge_none": [nudge],
    "old_that_N_l1": [nudge, "--nudge-word", "that", "--nudge-context-category", "N", "--nudge-lambda", "1"],
    "spec_that_N_l1": [nudge, "--nudge-spec", "that:1:N"],
    "spec_two": [nudge, "--nudge-spec", "that:1:N,what:-0.5:N,who:-0.5:N"],
}
only = sys.argv[2:] or list(runs)
for name in only:
    out = scratch / name
    print("running", name, flush=True)
    lex = ["--lexicon-path", LEXI] if (LEXI and runs[name][0] == nudge) else []
    r = subprocess.run([sys.executable, *runs[name], "--output-dir", str(out), *lex, *common],
                       capture_output=True, text=True)
    ok = (out / "final_model" / "model.safetensors").exists()
    print(" ->", "ok" if ok else "FAILED", flush=True)
    if not ok:
        print(r.stdout[-1500:], r.stderr[-1500:])
W = {n: load_file(str(scratch / n / "final_model" / "model.safetensors")) for n in runs
     if (scratch / n / "final_model" / "model.safetensors").exists()}
print("\nmax |dW| over all tensors, and number of tensors that differ")
for a, b in itertools.combinations(W, 2):
    d = [(W[a][k].float() - W[b][k].float()).abs().max().item() for k in W[a]]
    nd = sum(x > 0 for x in d)
    print(f"{a:14s} vs {b:14s}: max {max(d):.3e}  differing tensors {nd}/{len(d)}")

# NaN check + per-word aux for the multi-entry smoke run
if "spec_two" in W:
    log = json.load(open(scratch / "spec_two" / "training_log.json"))
    bad = [n for n, t in W["spec_two"].items() if not torch.isfinite(t.float()).all()]
    print("\nspec_two non-finite tensors:", bad, "| nan in total_losses:",
          any(math.isnan(x) for x in log["total_losses"]))
    for k, v in log["per_word"].items():
        print(f"  {k:8s} aux_nll first/last {v['aux_nll'][0]:.4f} / {v['aux_nll'][-1]:.4f}  "
              f"nElig {v['n_eligible']}  mean_logp first/last {v['mean_logp'][0]:.4f} / {v['mean_logp'][-1]:.4f}")
