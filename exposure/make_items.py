r"""Build the fixed item set for the critical-token exposure study (exploratory, phase 4).

Zorro: 500 pairs per paradigm, except filler-gap-wh_question_object, which is kept whole
(2,000 pairs) so that scoring can be checked against each run's zorro_eval.json.
BLiMP: 200 pairs per paradigm.

Zorro sentences are kept exactly as in the registered evaluation (title-cased names
included; note that the 8k tokenizer has no lowercase normaliser, so capitalised words
start with [UNK]). BLiMP sentences are lowercased and final punctuation is split off,
to match the training text format (AO-CHILDES is lowercased, punctuation separated).

Usage (needs a BLiMP checkout, https://github.com/alexwarstadt/blimp):
    python exposure/make_items.py --blimp-dir PATH/blimp/data
Writes exposure/items.json. The committed items.json is the frozen set; do not regenerate.
"""
import argparse, glob, hashlib, json, os, random, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZORRO = ROOT / "data" / "zorro" / "Zorro" / "sentences" / "babyberta"
SEED, N_ZORRO, N_BLIMP = 2026, 500, 200
FULL = {"filler-gap-wh_question_object"}


def blimp_norm(s):
    s = s.strip().lower()
    s = re.sub(r"\s*([.?!,])\s*$", r" \1", s)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blimp-dir", required=True)
    ap.add_argument("--out", default=str(Path(__file__).with_name("items.json")))
    a = ap.parse_args()
    rng = random.Random(SEED)
    items = []
    for f in sorted(ZORRO.glob("*.txt")):
        name = f.stem
        L = [l.strip() for l in open(f, encoding="utf-8") if l.strip()]
        pairs = [(L[i + 1], L[i]) for i in range(0, len(L), 2)]      # odd lines ungrammatical
        idx = list(range(len(pairs))) if name in FULL else sorted(rng.sample(range(len(pairs)), N_ZORRO))
        items += [{"bench": "zorro", "paradigm": name, "pair_id": i, "good": pairs[i][0], "bad": pairs[i][1]} for i in idx]
    for f in sorted(glob.glob(os.path.join(a.blimp_dir, "*.jsonl"))):
        name = Path(f).stem
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        idx = sorted(rng.sample(range(len(rows)), N_BLIMP))
        items += [{"bench": "blimp", "paradigm": name, "pair_id": i,
                   "good": blimp_norm(rows[i]["sentence_good"]), "bad": blimp_norm(rows[i]["sentence_bad"])} for i in idx]
    blob = json.dumps(items, ensure_ascii=False, sort_keys=True)
    out = {"seed": SEED, "n_zorro_per_paradigm": N_ZORRO, "n_blimp_per_paradigm": N_BLIMP,
           "full_paradigms": sorted(FULL), "n_items": len(items),
           "items_sha256": hashlib.sha256(blob.encode()).hexdigest(), "items": items}
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(items)} pairs; sha256 {out['items_sha256'][:12]}")


if __name__ == "__main__":
    main()
