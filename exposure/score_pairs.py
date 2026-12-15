r"""Score every item in exposure/items.json with one trained model (exploratory, phase 4).

For each sentence it stores the masked log-probability of every non-special token
(the same masked pseudo-log-likelihood scoring as scripts/evaluate_zorro.py, via
phase2/score_one_token.token_scores). It writes, into the run directory:

  exposure_tokens.npz   token ids and log-probs for every sentence (ragged, flattened)
  exposure_pairs.csv.gz one row per pair: margin, critical-token term, rest of margin

The critical tokens of a pair are its multiset difference at the token level: the
tokens that occur more often in one member than in the other (for a repeated token
with excess k, the first k occurrences). critical = sum lp(critical tokens in good)
- sum lp(critical tokens in bad); rest = margin - critical. Order-only pairs have
critical = 0.

Check: accuracy on the full filler-gap-wh_question_object paradigm (2,000 pairs) must
match the run's zorro_eval.json to within 0.002, otherwise nothing is written.

Usage:
    python exposure/score_pairs.py --run-dir results/phase1_direct/<run>
"""
import argparse, csv, gzip, hashlib, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "phase2"))
from transformers import RobertaForMaskedLM          # noqa: E402
from evaluate_zorro import find_tokenizer            # noqa: E402
from score_one_token import token_scores, TOLERANCE  # noqa: E402

CHECK_PARADIGM = "filler-gap-wh_question_object"


def critical_mask(a, b):
    """Boolean mask over a's tokens marking its excess tokens relative to b."""
    excess = Counter(a) - Counter(b)
    mask = []
    for t in a:
        if excess[t] > 0:
            mask.append(True); excess[t] -= 1
        else:
            mask.append(False)
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--items", type=Path, default=Path(__file__).with_name("items.json"))
    ap.add_argument("--limit", type=int, default=None, help="testing only: score the first N pairs")
    ap.add_argument("--skip-check", action="store_true", help="testing only")
    a = ap.parse_args()
    run = a.run_dir
    model_dir = run / "final_model"
    if not model_dir.exists():
        raise SystemExit(f"{run.name}: no final_model")
    spec = json.load(open(a.items, encoding="utf-8"))
    items = spec["items"][: a.limit] if a.limit else spec["items"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = find_tokenizer(model_dir)
    model = RobertaForMaskedLM.from_pretrained(model_dir).to(device).eval()
    special = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    enc = lambda s: tok(s, truncation=True, max_length=128)["input_ids"]
    good = [enc(x["good"]) for x in items]; bad = [enc(x["bad"]) for x in items]
    lp_good = token_scores(model, tok, good, device)
    lp_bad = token_scores(model, tok, bad, device)
    words = lambda ids: [t for t in ids if t not in special]

    rows, acc_check = [], []
    for x, g, b, lg, lb in zip(items, good, bad, lp_good, lp_bad):
        wg, wb = words(g), words(b)
        assert len(wg) == len(lg) and len(wb) == len(lb)
        mg, mb = critical_mask(wg, wb), critical_mask(wb, wg)
        margin = sum(lg) - sum(lb)
        crit = sum(v for v, m in zip(lg, mg) if m) - sum(v for v, m in zip(lb, mb) if m)
        rows.append({"bench": x["bench"], "paradigm": x["paradigm"], "pair_id": x["pair_id"],
                     "margin": round(margin, 5), "critical": round(crit, 5), "rest": round(margin - crit, 5),
                     "n_crit_good": sum(mg), "n_crit_bad": sum(mb),
                     "crit_good_tokens": " ".join(tok.convert_ids_to_tokens([t for t, m in zip(wg, mg) if m])),
                     "crit_bad_tokens": " ".join(tok.convert_ids_to_tokens([t for t, m in zip(wb, mb) if m]))})
        if x["paradigm"] == CHECK_PARADIGM:
            acc_check.append(margin > 0)

    check = {"paradigm": CHECK_PARADIGM, "n": len(acc_check)}
    if acc_check:
        check["accuracy"] = sum(acc_check) / len(acc_check)
    if not a.skip_check:
        official = {p["paradigm"]: p["accuracy"] for p in json.load(open(run / "zorro_eval.json"))["paradigm_results"]}
        check["official_accuracy"] = official[CHECK_PARADIGM]
        if len(acc_check) != 2000 or abs(check["accuracy"] - official[CHECK_PARADIGM]) > TOLERANCE:
            raise SystemExit(f"{run.name}: check failed {check}; nothing written")

    flat = lambda L: np.array([v for s in L for v in s])
    lens = lambda L: np.array([len(s) for s in L], dtype=np.int32)
    tmp = run / "exposure_tokens.tmp.npz"
    np.savez_compressed(tmp, good_ids=flat([words(g) for g in good]).astype(np.int16),
                        bad_ids=flat([words(b) for b in bad]).astype(np.int16),
                        good_lp=flat(lp_good).astype(np.float32), bad_lp=flat(lp_bad).astype(np.float32),
                        good_len=lens(lp_good), bad_len=lens(lp_bad))
    tmp.replace(run / "exposure_tokens.npz")
    tmpc = run / "exposure_pairs.tmp.csv.gz"
    with gzip.open(tmpc, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmpc.replace(run / "exposure_pairs.csv.gz")
    meta = {"run": run.name, "items_sha256": spec["items_sha256"], "n_pairs": len(rows),
            "limit": a.limit, "check": check, "device": str(device)}
    json.dump(meta, open(run / "exposure_meta.json", "w"), indent=2)
    print(f"{run.name}: {len(rows)} pairs scored; check {check}")


if __name__ == "__main__":
    main()
