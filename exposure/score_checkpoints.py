r"""Step 1c of phase 4 (exposure/PLAN_step1c.md): score exposure/items.json with a training checkpoint.

Same scoring as exposure/score_pairs.py (token_scores, critical_mask), applied to
<run-dir>/checkpoint-<step>. Intermediate checkpoints have no zorro_eval.json, so there is no
accuracy check here; the analysis validates checkpoint-50000 against the run's exposure_pairs.csv.gz.

Usage:
    python exposure/score_checkpoints.py --run-dir results/phase1_direct/<run> --step 10000
Writes results/exposure/checkpoint_scores/<run>__step<step>.csv.gz (atomically).
"""
import argparse, csv, gzip, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "phase2")); sys.path.insert(0, str(ROOT / "exposure"))
from transformers import RobertaForMaskedLM          # noqa: E402
from evaluate_zorro import find_tokenizer            # noqa: E402
from score_one_token import token_scores             # noqa: E402
from score_pairs import critical_mask                # noqa: E402

OUT = ROOT / "results" / "exposure" / "checkpoint_scores"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--step", type=int, required=True)
    a = ap.parse_args()
    model_dir = a.run_dir / f"checkpoint-{a.step}"
    if not model_dir.exists():
        raise SystemExit(f"{model_dir} not found")
    items = json.load(open(ROOT / "exposure" / "items.json", encoding="utf-8"))["items"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = find_tokenizer(model_dir)
    model = RobertaForMaskedLM.from_pretrained(model_dir).to(device).eval()
    special = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    enc = lambda s: tok(s, truncation=True, max_length=128)["input_ids"]
    good = [enc(x["good"]) for x in items]; bad = [enc(x["bad"]) for x in items]
    lp_good = token_scores(model, tok, good, device)
    lp_bad = token_scores(model, tok, bad, device)
    words = lambda ids: [t for t in ids if t not in special]
    rows = []
    for x, g, b, lg, lb in zip(items, good, bad, lp_good, lp_bad):
        wg, wb = words(g), words(b)
        mg, mb = critical_mask(wg, wb), critical_mask(wb, wg)
        margin = sum(lg) - sum(lb)
        crit = sum(v for v, m in zip(lg, mg) if m) - sum(v for v, m in zip(lb, mb) if m)
        rows.append({"bench": x["bench"], "paradigm": x["paradigm"], "pair_id": x["pair_id"],
                     "margin": round(margin, 5), "critical": round(crit, 5), "rest": round(margin - crit, 5)})
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{a.run_dir.name}__step{a.step}.csv.gz"
    tmp = OUT / f"{a.run_dir.name}__step{a.step}.tmp.csv.gz"
    with gzip.open(tmp, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(out)
    print(f"{out.name}: {len(rows)} pairs")


if __name__ == "__main__":
    main()
