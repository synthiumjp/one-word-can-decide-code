r"""Count how spaCy tags 'that' in the training subsample (exploratory check for the paper).

Uses the same tagger as the lexicon build (en_core_web_sm). Reports the fine-grained tag
distribution of 'that' and, for DT tokens, whether spaCy parses them as a determiner of a
following noun (dep_ == 'det') or as a standalone demonstrative pronoun.

Run from the project root in Windows PowerShell:
    py -3.12 paper_checks\count_that_tags.py
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import spacy

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data" / "subsampled" / "childes_50pct" / "ao-childes.txt"))
    ap.add_argument("--model", default="en_core_web_sm")
    ap.add_argument("--out", default=str(ROOT / "results" / "paper_checks" / "that_tags.json"))
    a = ap.parse_args()
    nlp = spacy.load(a.model)
    tags, dt_dep, examples = Counter(), Counter(), {}
    lines = [l.strip() for l in open(a.corpus, encoding="utf-8") if "that" in l.lower()]
    for doc in nlp.pipe(lines, batch_size=256):
        for t in doc:
            if t.text.lower() != "that":
                continue
            tags[t.tag_] += 1
            if t.tag_ == "DT":
                use = "determiner" if t.dep_ == "det" else "pronoun"
                dt_dep[use] += 1
            else:
                use = t.tag_
            bucket = examples.setdefault(use, [])
            if len(bucket) < 5:
                bucket.append(doc.text)
    total = sum(tags.values())
    out = {"corpus": a.corpus, "sentences_with_that": len(lines), "that_tokens": total,
           "tags": dict(tags.most_common()), "DT_split_by_parse": dict(dt_dep), "examples": examples}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=2))


if __name__ == "__main__":
    main()
