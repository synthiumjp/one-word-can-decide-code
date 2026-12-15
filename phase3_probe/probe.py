r"""
Score one trained model on the exploratory probes (see phase3_probe/PLAN.md).

Tokenizer loading and masked scoring are the registered ones: find_tokenizer()
from scripts/evaluate_zorro.py and token_scores() from phase2/score_one_token.py
(each non-special token masked in turn). As a check, the object-question Zorro
paradigm is rescored and must match zorro_eval.json to within 0.002; otherwise
nothing is written.

Outputs, per model:
  factorial: mean pseudo-log-likelihood (PLL) of each condition;
      interaction  I = [PLL(+F+G) - PLL(+F-G)] - [PLL(-F+G) - PLL(-F-G)]   (nats)
      I_filler     the same contrast computed on the that/what token's score only
      I_rest       I - I_filler: the contrast on all other tokens (the dependency measure)
      interaction_share_positive, rest_share_positive: share of items with I > 0, I_rest > 0
      filler_main  mean[PLL(-F,.) - PLL(+F,.)]
      I_rest_by_verb
  that_det, that_comp, that_rel: mean masked log p("that") in each frame.
  items_sha256: hash of the items file used.

Usage:
    python phase3_probe/probe.py --run-dir results/phase2/<run> [--items phase3_probe/items.json]
Writes <run-dir>/probe.json (atomically).
"""
import argparse, hashlib, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "phase2"))
from transformers import RobertaForMaskedLM                          # noqa: E402
from evaluate_zorro import find_tokenizer                            # noqa: E402
from score_one_token import token_scores, score_paradigm, DEFAULT_ZORRO, TOLERANCE  # noqa: E402

CONDS = ("mFmG", "mFpG", "pFmG", "pFpG")
FILLER = {"mFmG": "that", "mFpG": "that", "pFmG": "what", "pFpG": "what"}


def encode(tok, sents):
    return [tok(s, truncation=True, max_length=128)["input_ids"] for s in sents]


def word_score(tok, ids, scores, word):
    """Masked log-probability of the single occurrence of `word` in one sentence."""
    special = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    wid = tok.convert_tokens_to_ids(word)
    words = [t for t in ids if t not in special]
    if words.count(wid) != 1:
        raise SystemExit(f"a sentence does not contain exactly one {word!r}")
    return scores[words.index(wid)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--items", type=Path, default=Path(__file__).resolve().parent / "items.json")
    ap.add_argument("--zorro-dir", type=Path, default=DEFAULT_ZORRO)
    a = ap.parse_args()
    model_dir = a.run_dir / "final_model"
    if not model_dir.exists():
        raise SystemExit(f"{model_dir} not found")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = find_tokenizer(model_dir)
    model = RobertaForMaskedLM.from_pretrained(model_dir).to(device).eval()
    raw = a.items.read_bytes()
    items = json.loads(raw.decode("utf-8"))

    # Check: the registered scoring reproduces this model's official object-question accuracy.
    z = a.run_dir / "zorro_eval.json"
    if not z.exists():
        raise SystemExit(f"{a.run_dir.name}: zorro_eval.json not found")
    official = {p["paradigm"]: p["accuracy"] for p in json.loads(z.read_text(encoding="utf-8"))["paradigm_results"]}
    par = "filler-gap-wh_question_object"
    check = score_paradigm(model, tok, a.zorro_dir / f"{par}.txt", "what", device)["accuracy"]
    if abs(check - official[par]) > TOLERANCE:
        raise SystemExit(f"{a.run_dir.name}: object-question accuracy {check:.4f} differs from zorro_eval.json "
                         f"({official[par]:.4f}); nothing written")

    fac = items["factorial"]
    n = len(fac)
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
    fmain = [((pll["mFmG"][i] + pll["mFpG"][i]) - (pll["pFmG"][i] + pll["pFpG"][i])) / 2 for i in range(n)]
    mean = lambda v: sum(v) / len(v)
    by_verb = {}
    for it, r in zip(fac, i_rest):
        by_verb.setdefault(it["verb"], []).append(r)

    res = {"run": a.run_dir.name, "n_items": n, "items_sha256": hashlib.sha256(raw).hexdigest(),
           "check_object_accuracy": check, "official_object_accuracy": official[par],
           "factorial": {**{f"pll_{c}": mean(pll[c]) for c in CONDS},
                         "interaction": mean(inter), "I_filler": mean(i_fil), "I_rest": mean(i_rest),
                         "interaction_share_positive": sum(x > 0 for x in inter) / n,
                         "rest_share_positive": sum(x > 0 for x in i_rest) / n,
                         "filler_main": mean(fmain),
                         "I_rest_by_verb": {v: mean(r) for v, r in sorted(by_verb.items())}}}
    for frame in ("that_det", "that_comp", "that_rel"):
        ids = encode(tok, items[frame])
        sc = token_scores(model, tok, ids, device)
        res[frame] = mean([word_score(tok, i, s, "that") for i, s in zip(ids, sc)])

    out = a.run_dir / "probe.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    tmp.replace(out)
    print(f"{a.run_dir.name}: probe written")


if __name__ == "__main__":
    main()
