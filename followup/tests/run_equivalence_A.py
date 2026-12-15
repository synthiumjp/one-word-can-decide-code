"""Equivalence check E-a for followup/PLAN_A.md (200 steps, seed 2101, 50% data, stage-2 settings).
Compares final weights of scripts/train_constrained.py with followup/train_grammar_nudge.py at nudge lambda 0,
for the real and the that->Comp lexicon; plus constrained-vs-constrained (run-to-run determinism) and a
lambda != 0 run that must differ. Run with Windows python from the project root:
    py -3.12 followup\\tests\\run_equivalence_A.py <scratch_parent_dir>
Writes <scratch>/equivalence_A.json."""
import json, subprocess, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
scratch = Path(sys.argv[1]) / f"equivA_{time.strftime('%Y%m%d_%H%M%S')}"
common = ["--seed", "2101", "--max-steps", "200", "--batch-size", "32",
          "--data-path", str(ROOT / "data/subsampled/childes_50pct/ao-childes.txt"),
          "--baseline-tokenizer", str(ROOT / "phase1/tokenizer"),
          "--lambda-constraint", "0.5", "--grammar-every-n-steps", "4", "--max-grammar-words", "12",
          "--save-steps", "10000", "--unary-mode", "correct"]
TC, GN = str(ROOT / "scripts/train_constrained.py"), str(ROOT / "followup/train_grammar_nudge.py")
LEX = {"R": str(ROOT / "data/lexicon/lexicon.json"), "T": str(ROOT / "data/lexicon/lexicon_that_comp.json")}
runs = {
    "tc_R_a": [TC, "--lexicon-path", LEX["R"]],
    "tc_R_b": [TC, "--lexicon-path", LEX["R"]],
    "gn_R_l0": [GN, "--lexicon-path", LEX["R"], "--nudge-word", "that", "--nudge-lambda", "0"],
    "gn_R_none": [GN, "--lexicon-path", LEX["R"]],
    "tc_T": [TC, "--lexicon-path", LEX["T"]],
    "gn_T_l0": [GN, "--lexicon-path", LEX["T"], "--nudge-word", "that", "--nudge-lambda", "0"],
    "gn_R_lneg": [GN, "--lexicon-path", LEX["R"], "--nudge-word", "that", "--nudge-lambda", "-0.5"],
}
for name, cmd in runs.items():
    out = scratch / name
    print("running", name, flush=True)
    r = subprocess.run([sys.executable, *cmd, "--output-dir", str(out), *common], capture_output=True, text=True)
    (scratch / f"{name}.log").write_text(r.stdout[-20000:] + "\n---STDERR---\n" + r.stderr[-20000:], encoding="utf-8")
    if r.returncode != 0:
        print("FAILED", name, r.stderr[-3000:]); sys.exit(1)

def w(name):
    d = scratch / name / "final_model"
    f = d / "model.safetensors"
    return load_file(str(f)) if f.exists() else torch.load(d / "pytorch_model.bin", map_location="cpu")

def maxdiff(a, b):
    A, B = w(a), w(b)
    assert A.keys() == B.keys()
    return max(float((A[k].float() - B[k].float()).abs().max()) for k in A)

pairs = [("tc_R_a", "tc_R_b"), ("tc_R_a", "gn_R_l0"), ("tc_R_a", "gn_R_none"), ("tc_T", "gn_T_l0"), ("tc_R_a", "gn_R_lneg")]
res = {f"{a}~{b}": maxdiff(a, b) for a, b in pairs}
expect = {"tc_R_a~tc_R_b": 0.0, "tc_R_a~gn_R_l0": 0.0, "tc_R_a~gn_R_none": 0.0, "tc_T~gn_T_l0": 0.0}
ok = all(res[k] == 0.0 for k in expect) and res["tc_R_a~gn_R_lneg"] > 0
out = {"scratch": str(scratch), "max_abs_weight_diff": res, "pass": ok}
(scratch / "equivalence_A.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
