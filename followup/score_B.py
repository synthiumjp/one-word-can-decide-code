r"""Score followup/items_B_pairs.json with one locally trained masked model (BabyBERTa runs of this project).

Same scoring as exposure/score_pairs.py (masked PLL via phase2/score_one_token.token_scores), but it never
writes into the run directory: output goes to <out-root>/<name>/{B_pairs.csv.gz, meta.json}.

Sanity check before writing: the first 200 pairs of Zorro filler-gap-wh_question_object from
exposure/items.json are scored too, and their margins must equal the run's own exposure_pairs.csv.gz
margins (when that file exists and the model is final_model) to within 1e-3 nats.

Usage (Windows python, GPU):
  py -3.12 followup/score_B.py --model-dir results/nudge/grid/<run>/final_model --name nudge__<run>
  py -3.12 followup/score_B.py --model-dir results/nudge/grid/<run>/checkpoint-10000 --name K__<run>__10000 --no-check
"""
import argparse, csv, gzip, json, sys, time
from collections import Counter
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "phase2"))
from transformers import RobertaForMaskedLM          # noqa: E402
from evaluate_zorro import find_tokenizer            # noqa: E402
from score_one_token import token_scores             # noqa: E402

CHECK_PAR, N_CHECK = "filler-gap-wh_question_object", 200


def critical_mask(a, b):
    excess = Counter(a) - Counter(b)
    out = []
    for t in a:
        if excess[t] > 0:
            out.append(True); excess[t] -= 1
        else:
            out.append(False)
    return out


def score(model, tok, items, device):
    special = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    enc = lambda s: tok(s, truncation=True, max_length=128)["input_ids"]
    good = [enc(x["good"]) for x in items]; bad = [enc(x["bad"]) for x in items]
    lg_all, lb_all = token_scores(model, tok, good, device), token_scores(model, tok, bad, device)
    rows = []
    for x, g, b, lg, lb in zip(items, good, bad, lg_all, lb_all):
        wg, wb = [t for t in g if t not in special], [t for t in b if t not in special]
        assert len(wg) == len(lg) and len(wb) == len(lb)
        mg, mb = critical_mask(wg, wb), critical_mask(wb, wg)
        margin = sum(lg) - sum(lb)
        crit = sum(v for v, m in zip(lg, mg) if m) - sum(v for v, m in zip(lb, mb) if m)
        rows.append({"bench": x["bench"], "paradigm": x["paradigm"], "pair_id": x["pair_id"],
                     "margin": round(margin, 5), "critical": round(crit, 5), "rest": round(margin - crit, 5),
                     "s_good": round(sum(lg), 5), "s_bad": round(sum(lb), 5)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--items", type=Path, default=ROOT / "followup/items_B_pairs.json")
    ap.add_argument("--out-root", type=Path, default=ROOT / "results/followup/B/local")
    ap.add_argument("--no-check", action="store_true", help="checkpoints: no exposure_pairs to compare against")
    a = ap.parse_args()
    out = a.out_root / a.name
    if (out / "meta.json").exists():
        print(f"{a.name}: already scored"); return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = find_tokenizer(a.model_dir)
    model = RobertaForMaskedLM.from_pretrained(a.model_dir).to(device).eval()
    check = {"done": False}
    ref_file = a.model_dir.parent / "exposure_pairs.csv.gz"
    if not a.no_check and a.model_dir.name == "final_model" and ref_file.exists():
        ex = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
        sub = [x for x in ex if x["paradigm"] == CHECK_PAR][:N_CHECK]
        mine = {r["pair_id"]: r["margin"] for r in score(model, tok, sub, device)}
        ref = {}
        with gzip.open(ref_file, "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["paradigm"] == CHECK_PAR and len(ref) < 10 ** 9:
                    ref[type(sub[0]["pair_id"])(r["pair_id"])] = float(r["margin"])
        diffs = [abs(mine[k] - ref[k]) for k in mine]
        check = {"done": True, "n": len(diffs), "max_abs_diff": max(diffs)}
        if check["max_abs_diff"] > 1e-3:
            raise SystemExit(f"{a.name}: check failed {check}; nothing written")
    spec = json.load(open(a.items, encoding="utf-8"))
    t0 = time.time()
    rows = score(model, tok, spec["items"], device)
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "B_pairs.csv.gz", "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump({"name": a.name, "model_dir": str(a.model_dir), "items_sha256": spec["items_sha256"],
               "n_pairs": len(rows), "check": check, "device": str(device), "seconds": round(time.time() - t0, 1)},
              open(out / "meta.json", "w"), indent=2)
    print(f"{a.name}: {len(rows)} pairs in {time.time() - t0:.0f}s; check {check}")


if __name__ == "__main__":
    main()
