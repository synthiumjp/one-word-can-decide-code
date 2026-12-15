"""
Phase 2: write the three one-word lexicons. Each is the real lexicon with the
category of exactly one word type changed. Nothing else differs.

    lexicon_that_comp.json   "that"  Det -> Comp   (arm T)
    lexicon_what_pro.json    "what"  Wh  -> Pro    (arm W)
    lexicon_it_comp.json     "it"    Pro -> Comp   (arm P, placebo)

The tokenizer splits contractions ("that's" -> that ' s), so the token "that"
inside a contraction is relabelled too. The lexicon's own "that's" and
"what's" entries are never looked up by the training code.

Usage (repo root):  python phase2/make_one_word_lexicons.py           (write the files)
                    python phase2/make_one_word_lexicons.py --check   (verify the files on disk)
"""
import copy, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEX = ROOT / "data" / "lexicon"
CHANGES = {
    "lexicon_that_comp.json": ("that", "Det", "Comp"),
    "lexicon_what_pro.json": ("what", "Wh", "Pro"),
    "lexicon_it_comp.json": ("it", "Pro", "Comp"),
}


def check():
    """Verify the three files on disk: identical to the real lexicon except the one word."""
    real = json.load(open(LEX / "lexicon.json", encoding="utf-8"))
    for name, (word, old, new) in CHANGES.items():
        lex = json.load(open(LEX / name, encoding="utf-8"))
        changed = sorted(w for w in set(real) | set(lex) if real.get(w) != lex.get(w))
        expected = dict(real[word], cat=new)
        if changed != [word] or lex[word] != expected or real[word].get("cat") != old:
            raise SystemExit(f"{name}: expected only {word!r} {old} -> {new}; differing words: {changed[:5]}")
        print(f"[OK] {name}: only {word!r} differs ({old} -> {new})")


def main():
    import sys
    if "--check" in sys.argv:
        return check()
    real = json.load(open(LEX / "lexicon.json", encoding="utf-8"))
    for name, (word, old, new) in CHANGES.items():
        lex = copy.deepcopy(real)
        entry = lex[word]
        if not isinstance(entry, dict) or entry.get("cat") != old:
            raise SystemExit(f"{word!r}: expected category {old}, found {entry}")
        entry["cat"] = new
        changed = [w for w in real if real[w] != lex[w]]
        assert changed == [word], changed
        with open(LEX / name, "w", encoding="utf-8", newline="\n") as f:
            json.dump(lex, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"{name}: {word!r} {old} -> {new}; {len(lex)} word types, 1 changed")


if __name__ == "__main__":
    main()
