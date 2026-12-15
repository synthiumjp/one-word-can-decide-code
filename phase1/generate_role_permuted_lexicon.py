"""
Phase 1 stage 2 control: role-permuted lexicon ("real categories, scrambled rules").

The random-lexicon control shuffles categories across WORDS, so it destroys
which words belong together. This control keeps every word class intact and
permutes the category LABELS instead: all determiners still share one label,
but that label now sits in (say) the verb slot of the grammar. Class membership
is preserved; the syntactic role the rules give each class is not.

Constraints on the permutation
- Only the ten categories that occur in a grammar rule are permuted
  (Det N V Pro Name Adj Aux P Comp Wh). Adv and UNK occur in no rule and
  stay fixed.
- No category may map to itself or to a category with the same rule role:
  {Comp, Wh} both head CP -> X S; {Pro, Name} are both bare NPs.

Usage:
    py -3.12 phase1/generate_role_permuted_lexicon.py --seed 4101
"""

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PERMUTED = ["Det", "N", "V", "Pro", "Name", "Adj", "Aux", "P", "Comp", "Wh"]
ROLE_CLASS = {"Comp": "CP_HEAD", "Wh": "CP_HEAD", "Pro": "BARE_NP", "Name": "BARE_NP"}


def role(cat: str) -> str:
    return ROLE_CLASS.get(cat, cat)


def draw_permutation(seed: int) -> dict:
    rng = random.Random(seed)
    for _ in range(100000):
        target = PERMUTED[:]
        rng.shuffle(target)
        mapping = dict(zip(PERMUTED, target))
        if all(role(a) != role(b) for a, b in mapping.items()):
            return mapping
    raise RuntimeError("no valid permutation found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lexicon", default=str(ROOT / "data" / "lexicon" / "lexicon.json"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    lexicon = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    mapping = draw_permutation(args.seed)

    out = {}
    for word, entry in lexicon.items():
        cat = entry["cat"]
        # features are cleared, as in the random-lexicon control
        out[word] = {"cat": mapping.get(cat, cat), "features": {}}

    # every original class must still be one class under its new label
    by_old = {}
    for word, entry in lexicon.items():
        by_old.setdefault(entry["cat"], set()).add(out[word]["cat"])
    assert all(len(v) == 1 for v in by_old.values()), "a class was split"
    output = Path(args.output) if args.output else (
        ROOT / "data" / "lexicon" / f"lexicon_rolepermuted_{args.seed}.json")
    output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(str(output).replace(".json", ".mapping.json")).write_text(
        json.dumps({"seed": args.seed, "mapping": mapping}, indent=2), encoding="utf-8")

    print(f"seed {args.seed}: " + ", ".join(f"{a}->{b}" for a, b in mapping.items()))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
