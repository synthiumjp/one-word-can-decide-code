r"""Step 1b of phase 4: run the phase-3 probe on saved training checkpoints (see exposure/PLAN_step1b.md).

Same items (phase3_probe/items.json, frozen) and the same scoring as phase3_probe/probe.py
(find_tokenizer, token_scores, word_score), applied to <run-dir>/checkpoint-<step> instead of
final_model. Intermediate checkpoints have no zorro_eval.json, so instead of probe.py's accuracy
check this script records Zorro filler-gap object and subject accuracy for each checkpoint; the
analysis validates checkpoint-50000 against the run's existing probe.json.

Usage:
    python exposure/probe_checkpoints.py --run-dir results/phase1_direct/<run> --step 10000
Writes results/exposure/probe_trajectory/<run>__step<step>.json (atomically).
"""
import argparse, hashlib, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "phase2")); sys.path.insert(0, str(ROOT / "phase3_probe"))
from transformers import RobertaForMaskedLM                                 # noqa: E402
from evaluate_zorro import find_tokenizer                                   # noqa: E402
from score_one_token import token_scores, score_paradigm, DEFAULT_ZORRO     # noqa: E402
from probe import CONDS, FILLER, encode, word_score                         # noqa: E402

ITEMS = ROOT / "phase3_probe" / "items.json"
OUT = ROOT / "results" / "exposure" / "probe_trajectory"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--step", type=int, required=True)
    a = ap.parse_args()
    model_dir = a.run_dir / f"checkpoint-{a.step}"
    if not model_dir.exists():
        raise SystemExit(f"{model_dir} not found")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = find_tokenizer(model_dir)
    model = RobertaForMaskedLM.from_pretrained(model_dir).to(device).eval()
    raw = ITEMS.read_bytes()
    items = json.loads(raw.decode("utf-8"))

    fac = items["factorial"]; n = len(fac)
    pll, fil = {}, {}
    for c in CONDS:
        ids = encode(tok, [it[c] for it in fac])
        sc = token_scores(model, tok, ids, device)
        pll[c] = [sum(s) for s in sc]
        fil[c] = [word_score(tok, i, s, FILLER[c]) for i, s in zip(ids, sc)]
    contrast = lambda d, i: (d["pFpG"][i] - d["pFmG"][i]) - (d["mFpG"][i] - d["mFmG"][i])
    inter = [contrast(pll, i) for i in range(n)]
    i_fil = [contrast(fil, i) for i in range(n)]
    i_rest = [x - y for x, y in zip(inter, i_fil)]
    mean = lambda v: sum(v) / len(v)
    res = {"run": a.run_dir.name, "step": a.step, "n_items": n, "items_sha256": hashlib.sha256(raw).hexdigest(),
           "factorial": {**{f"pll_{c}": mean(pll[c]) for c in CONDS},
                         "interaction": mean(inter), "I_filler": mean(i_fil), "I_rest": mean(i_rest),
                         "interaction_share_positive": sum(x > 0 for x in inter) / n,
                         "rest_share_positive": sum(x > 0 for x in i_rest) / n}}
    for frame in ("that_det", "that_comp", "that_rel"):
        ids = encode(tok, items[frame])
        sc = token_scores(model, tok, ids, device)
        res[frame] = mean([word_score(tok, i, s, "that") for i, s in zip(ids, sc)])
    for key, (par, wh) in {"object": ("filler-gap-wh_question_object", "what"),
                           "subject": ("filler-gap-wh_question_subject", "who")}.items():
        res[f"zorro_{key}_accuracy"] = score_paradigm(model, tok, DEFAULT_ZORRO / f"{par}.txt", wh, device)["accuracy"]

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{a.run_dir.name}__step{a.step}.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    tmp.replace(out)
    print(f"{out.name} written")


if __name__ == "__main__":
    main()
