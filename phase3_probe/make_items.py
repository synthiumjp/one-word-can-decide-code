r"""
Build the item sets for the two exploratory probes (see phase3_probe/PLAN.md).

Names and nouns come from Zorro's filler-gap-wh_question_object paradigm. Nouns are
kept only if the project tokenizer encodes them as one token and the real lexicon
labels them N (this drops words such as "back" or "stand" that are often not nouns).
Verbs are a fixed list of obligatorily transitive verbs (lexicon feature
trans = "trans"), each one token, so that "could V ." is reliably ungrammatical
and "could V the N ." grammatical. Names are kept as Zorro has them (the tokenizer
splits them, exactly as in the registered scoring).

Probe A, filler x gap (Wilcox et al. 2018 design), clause-complement frame:
    -F -G  NAME knows that the N1 could V the N2 .   (grammatical)
    -F +G  NAME knows that the N1 could V .          (ungrammatical)
    +F -G  NAME knows what the N1 could V the N2 .   (ungrammatical)
    +F +G  NAME knows what the N1 could V .          (grammatical)

Probe B, log p("that") with "that" masked, in three frames:
    det    NAME saw that N1 .                         ("that" as a determiner)
    comp   NAME knows that the N1 could V the N2 .    ("that" as a complementiser)
    rel    NAME saw the N1 that the N2 could V .      ("that" as a relativiser, Zorro-like)

Usage:
    python phase3_probe/make_items.py [--zorro-dir DIR] [--n 1000] [--seed 2026]
Writes phase3_probe/items.json (deterministic for a given seed).
"""
import argparse, json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ZORRO = ROOT / "data" / "zorro" / "Zorro" / "sentences" / "babyberta"
GOOD = re.compile(r"^(\w+) (\w+) the (\w+) that the (\w+) could (\w+) \.$")


VERBS = ["make", "find", "bring", "take", "hold", "get"]


def vocabulary(zorro_dir, tok, lexicon):
    lines = [l.strip() for l in open(zorro_dir / "filler-gap-wh_question_object.txt", encoding="utf-8") if l.strip()]
    names, nouns, verbs = set(), set(), set()
    for g in lines[1::2]:                       # even lines: grammatical
        m = GOOD.match(g)
        if m:
            names.add(m[1]); nouns.update([m[3], m[4]])
    one = lambda w: len(tok.tokenize(w)) == 1
    cat = lambda w: (lexicon.get(w) or {}).get("cat")
    nouns = sorted(w for w in nouns if one(w) and cat(w) == "N")
    verbs = []
    for v in VERBS:
        e = lexicon.get(v) or {}
        if not one(v) or e.get("cat") != "V" or e.get("features", {}).get("trans") != "trans":
            raise SystemExit(f"verb {v!r} is not a single-token obligatorily transitive V in the lexicon")
        verbs.append(v)
    if len(nouns) < 10 or not names:
        raise SystemExit("too few single-token words found in the Zorro paradigm")
    return sorted(names), nouns, verbs


def build(names, nouns, verbs, n, seed):
    rng = random.Random(seed)
    fac, det, comp, rel = [], [], [], []
    for _ in range(n):
        nm, v = rng.choice(names), rng.choice(verbs)
        n1, n2 = rng.sample(nouns, 2)
        fac.append({"verb": v, "mFmG": f"{nm} knows that the {n1} could {v} the {n2} .",
                    "mFpG": f"{nm} knows that the {n1} could {v} .",
                    "pFmG": f"{nm} knows what the {n1} could {v} the {n2} .",
                    "pFpG": f"{nm} knows what the {n1} could {v} ."})
        det.append(f"{nm} saw that {n1} .")
        comp.append(f"{nm} knows that the {n1} could {v} the {n2} .")
        rel.append(f"{nm} saw the {n1} that the {n2} could {v} .")
    return {"factorial": fac, "that_det": det, "that_comp": comp, "that_rel": rel}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zorro-dir", type=Path, default=DEFAULT_ZORRO)
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "phase1" / "tokenizer" / "tokenizer.json")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "items.json")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=str(a.tokenizer), cls_token="[CLS]", sep_token="[SEP]",
                                  mask_token="[MASK]", pad_token="[PAD]", unk_token="[UNK]")
    lexicon = json.loads((ROOT / "data" / "lexicon" / "lexicon.json").read_text(encoding="utf-8"))
    names, nouns, verbs = vocabulary(a.zorro_dir, tok, lexicon)
    items = build(names, nouns, verbs, a.n, a.seed)
    items["meta"] = {"seed": a.seed, "n": a.n, "names": names, "nouns": nouns, "verbs": verbs}
    a.out.write_text(json.dumps(items, indent=1), encoding="utf-8")
    print(f"wrote {a.out}: {a.n} items per set; {len(names)} names, {len(nouns)} nouns, {len(verbs)} verbs")


if __name__ == "__main__":
    main()
