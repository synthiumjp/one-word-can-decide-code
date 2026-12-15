r"""
Phase 2 registered outcome measure: the one-token term.

In both filler-gap paradigms of Zorro each pair differs by exactly one token:
"what" (object questions) or "who" (subject questions) in the ungrammatical
sentence, "that" in the grammatical one. Every other token occurs in both.

For one model this script computes, over all 2,000 pairs of each paradigm,

    one_token_term = mean[ log p("that" | grammatical sentence, "that" masked)
                         - log p(wh-word | ungrammatical sentence, wh-word masked) ]

with the tokenizer and masked scoring of scripts/evaluate_zorro.py, together
with the two halves of the term and the paradigm accuracy. The accuracy is
compared with zorro_eval.json as a check that the scoring is the registered one.

Usage:
    python phase2/score_one_token.py --run-dir results/phase2/<run> [--out FILE]
Writes <run-dir>/one_token.json unless --out is given.
"""
import argparse, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from transformers import RobertaForMaskedLM                 # noqa: E402
from evaluate_zorro import find_tokenizer                   # noqa: E402

PARADIGMS = {"object": ("filler-gap-wh_question_object", "what"),
             "subject": ("filler-gap-wh_question_subject", "who")}
DEFAULT_ZORRO = ROOT / "data" / "zorro" / "Zorro" / "sentences" / "babyberta"
TOLERANCE = 0.002


@torch.no_grad()
def token_scores(model, tok, sentences, device, rows_per_batch=384):
    """Masked log-probability of every non-special token; one list per sentence."""
    special = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    rows = [(s, p) for s, ids in enumerate(sentences) for p in range(len(ids)) if ids[p] not in special]
    out = [[] for _ in sentences]
    for start in range(0, len(rows), rows_per_batch):
        chunk = rows[start:start + rows_per_batch]
        width = max(len(sentences[s]) for s, _ in chunk)
        batch = torch.full((len(chunk), width), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(chunk), width), dtype=torch.long)
        true = torch.empty(len(chunk), dtype=torch.long)
        pos = torch.empty(len(chunk), dtype=torch.long)
        for r, (s, p) in enumerate(chunk):
            ids = sentences[s]
            batch[r, :len(ids)] = torch.tensor(ids)
            att[r, :len(ids)] = 1
            true[r] = ids[p]; pos[r] = p
            batch[r, p] = tok.mask_token_id
        logits = model(input_ids=batch.to(device), attention_mask=att.to(device)).logits.float()
        ar = torch.arange(len(chunk), device=device)
        lp = torch.log_softmax(logits[ar, pos.to(device)], dim=-1)[ar, true.to(device)].tolist()
        for (s, _), v in zip(chunk, lp):
            out[s].append(v)
    return out


def score_paradigm(model, tok, path, wh_word, device):
    lines = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    if len(lines) % 2:
        raise SystemExit(f"{path}: odd number of lines")
    special = {tok.cls_token_id, tok.sep_token_id, tok.pad_token_id}
    wh_id, that_id = tok.convert_tokens_to_ids(wh_word), tok.convert_tokens_to_ids("that")
    enc = lambda s: tok(s, truncation=True, max_length=128)["input_ids"]
    bad = [enc(lines[i]) for i in range(0, len(lines), 2)]        # odd lines: ungrammatical
    good = [enc(lines[i + 1]) for i in range(0, len(lines), 2)]   # even lines: grammatical
    words = lambda ids: [t for t in ids if t not in special]
    for b, g in zip(bad, good):
        wb, wg = words(b), words(g)
        if wb.count(wh_id) != 1 or wg.count(that_id) != 1:
            raise SystemExit(f"{path}: a pair does not contain exactly one {wh_word!r} / 'that'")
        rest_b = sorted(t for t in wb if t != wh_id); rest_g = sorted(t for t in wg if t != that_id)
        if rest_b != rest_g:
            raise SystemExit(f"{path}: a pair differs in more than the one token")
    lp_bad = token_scores(model, tok, bad, device)
    lp_good = token_scores(model, tok, good, device)
    that_lp = [lp[words(g).index(that_id)] for g, lp in zip(good, lp_good)]
    wh_lp = [lp[words(b).index(wh_id)] for b, lp in zip(bad, lp_bad)]
    n = len(bad)
    margins = [sum(g) - sum(b) for g, b in zip(lp_good, lp_bad)]
    term = [t - w for t, w in zip(that_lp, wh_lp)]
    return {"n_pairs": n,
            "one_token_term": sum(term) / n,
            "that_logprob": sum(that_lp) / n,
            "wh_logprob": sum(wh_lp) / n,
            "margin": sum(margins) / n,
            "rest_of_margin": (sum(margins) - sum(term)) / n,
            "accuracy": sum(m > 0 for m in margins) / n,
            "wh_word": wh_word}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--zorro-dir", default=str(DEFAULT_ZORRO))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    model_dir = run_dir / "final_model"
    if not model_dir.exists():
        raise SystemExit(f"no final_model in {run_dir}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = find_tokenizer(model_dir)
    model = RobertaForMaskedLM.from_pretrained(model_dir).to(device).eval()
    result = {"run": run_dir.name}
    z = run_dir / "zorro_eval.json"
    if not z.exists():
        raise SystemExit(f"{run_dir.name}: zorro_eval.json not found; the run must be evaluated first")
    official = {p["paradigm"]: p["accuracy"] for p in json.load(open(z))["paradigm_results"]}
    worst = 0.0
    for key, (paradigm, wh) in PARADIGMS.items():
        r = score_paradigm(model, tok, Path(a.zorro_dir) / f"{paradigm}.txt", wh, device)
        r["paradigm"] = paradigm
        r["official_accuracy"] = official[paradigm]
        worst = max(worst, abs(official[paradigm] - r["accuracy"]))
        result[key] = r
    result["max_accuracy_difference_from_zorro_eval"] = worst
    result["matches_zorro_eval"] = worst <= TOLERANCE
    if worst > TOLERANCE:
        raise SystemExit(f"{run_dir.name}: accuracy differs from zorro_eval.json by {worst:.4f}; nothing written")
    out = Path(a.out) if a.out else run_dir / "one_token.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=2)
    Path(tmp).replace(out)
    # The outcome itself is deliberately not printed: no registered outcome is looked at
    # until a stage is complete.
    print(f"{run_dir.name}: scored; accuracy matches zorro_eval.json")


if __name__ == "__main__":
    main()
