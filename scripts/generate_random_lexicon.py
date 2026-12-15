#!/usr/bin/env python3
"""
Random Lexicon Control (Control 1 from Pre-Registration)

Generates a shuffled lexicon where word→category mappings are randomly
permuted while preserving the overall category frequency distribution.

This controls for the possibility that grammar gains come from:
- Having any auxiliary loss (regularization effect)
- The computational structure of CKY parsing (structural inductive bias)
- The formal properties of the PCFG (rule topology)

What this REMOVES is the linguistic content: the knowledge that "the" is
a determiner, "dog" is a noun, etc. If the random lexicon produces the
same filler-gap gains as the real lexicon, then linguistic knowledge isn't
driving the effect.

Design decisions:
1. PERMUTE categories across words (not reassign randomly) — this exactly
   preserves the marginal distribution of categories. Same number of "N"
   words, same number of "V" words, etc.
2. Use a fixed random seed for reproducibility.
3. Preserve features structure (but features will be meaningless since
   they're attached to the wrong categories now).
4. Verify that the random lexicon produces non-degenerate grammar scores
   on a sample of training sentences.

Usage:
    python scripts/generate_random_lexicon.py \
        --lexicon data/lexicon/lexicon.json \
        --output data/lexicon/lexicon_random.json \
        --seed 99 \
        --verify-corpus data/processed/train.txt \
        --verify-grammar  # optional: run parse check
"""

import argparse
import json
import logging
import random
from collections import Counter
from copy import deepcopy
from pathlib import Path

logger = logging.getLogger(__name__)


def load_lexicon(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def shuffle_lexicon(lexicon: dict, seed: int = 99) -> dict:
    """
    Permute word→category mappings while preserving category distribution.

    Strategy: Extract the list of categories, shuffle them, reassign.
    This guarantees:
    - Exact same number of words per category as original
    - Every word gets exactly one category
    - No systematic relationship between word identity and category

    We also clear features since they're now meaningless (e.g., "num": "sg"
    on what used to be a noun but is now tagged as a verb).
    """
    rng = random.Random(seed)

    words = sorted(lexicon.keys())  # deterministic ordering
    categories = [lexicon[w]["cat"] for w in words]

    # Verify distribution before
    dist_before = Counter(categories)
    logger.info(f"Category distribution before shuffle: {dict(dist_before.most_common())}")

    # Shuffle categories
    rng.shuffle(categories)

    # Verify distribution preserved
    dist_after = Counter(categories)
    assert dist_before == dist_after, "Category distribution changed during shuffle!"
    logger.info("Category distribution preserved after shuffle ✓")

    # Count how many words kept their original category (should be ~1/|categories| by chance)
    same_count = sum(1 for w, new_cat in zip(words, categories)
                     if lexicon[w]["cat"] == new_cat)
    logger.info(f"Words that kept their category by chance: {same_count}/{len(words)} "
                f"({same_count/len(words)*100:.1f}%)")

    # Build new lexicon
    random_lexicon = {}
    for w, new_cat in zip(words, categories):
        random_lexicon[w] = {
            "cat": new_cat,
            "features": {},  # clear features — they're meaningless now
        }

    return random_lexicon


def verify_parse_coverage(random_lexicon: dict, corpus_path: str,
                          grammar=None, max_sentences: int = 1000) -> dict:
    """
    Verify that the random lexicon produces non-degenerate grammar scores.

    Checks:
    1. What fraction of words in the corpus are in the lexicon (should be same as original)
    2. What fraction of sentences get at least one category sequence that
       the grammar can parse (non-zero inside probability)
    """
    report = {"total_sentences": 0, "parseable": 0, "coverage": 0.0}

    corpus_path = Path(corpus_path)
    if not corpus_path.exists():
        logger.warning(f"Corpus not found at {corpus_path}, skipping verification")
        return report

    # Check word coverage
    words_found = 0
    words_total = 0
    unk_words = Counter()
    sentences_checked = 0

    with open(corpus_path, "r") as f:
        for line in f:
            words = line.strip().lower().split()
            if not words:
                continue
            for w in words:
                words_total += 1
                if w in random_lexicon:
                    words_found += 1
                else:
                    unk_words[w] += 1

            sentences_checked += 1
            if sentences_checked >= max_sentences:
                break

    coverage = words_found / words_total if words_total > 0 else 0
    report["word_coverage"] = coverage
    report["total_words"] = words_total
    report["known_words"] = words_found
    report["unk_types"] = len(unk_words)
    report["total_sentences"] = sentences_checked

    logger.info(f"Word coverage: {coverage:.1%} ({words_found}/{words_total})")
    logger.info(f"UNK word types: {len(unk_words)}")
    if unk_words:
        logger.info(f"Top UNK words: {unk_words.most_common(10)}")

    # If grammar provided, check actual parse scores
    if grammar is not None:
        try:
            from src.grammar.inside_outside import DifferentiableInsideAlgorithm

            inside = DifferentiableInsideAlgorithm(
                grammar=grammar, lexicon_map=random_lexicon, device="cpu"
            )

            parseable = 0
            unparseable = 0
            scores = []

            with open(corpus_path, "r") as f:
                for i, line in enumerate(f):
                    if i >= max_sentences:
                        break
                    sent = line.strip()
                    if not sent:
                        continue
                    score = inside.score_sentence(sent)
                    s = score.item()
                    if s > -1e8:  # not LOG_ZERO
                        parseable += 1
                        scores.append(s)
                    else:
                        unparseable += 1

            report["parseable"] = parseable
            report["unparseable"] = unparseable
            report["parse_rate"] = parseable / (parseable + unparseable) if (parseable + unparseable) > 0 else 0
            if scores:
                report["mean_score"] = sum(scores) / len(scores)
                report["min_score"] = min(scores)
                report["max_score"] = max(scores)

            logger.info(f"Parse rate: {report['parse_rate']:.1%} "
                        f"({parseable} parseable, {unparseable} unparseable)")
            if scores:
                logger.info(f"Score range: [{min(scores):.2f}, {max(scores):.2f}], "
                            f"mean: {sum(scores)/len(scores):.2f}")

        except ImportError:
            logger.warning("Could not import grammar modules for parse verification")

    return report


def compare_lexicons(original: dict, shuffled: dict):
    """Print a comparison of original vs shuffled for spot-checking."""
    # Show some concrete examples
    words_to_show = ["the", "dog", "run", "big", "he", "is", "what", "in",
                     "and", "not", "mommy", "eat", "a", "very", "who"]

    logger.info("\nSample word mappings (original → shuffled):")
    logger.info(f"  {'Word':15s} {'Original':10s} {'Shuffled':10s} {'Match?':8s}")
    logger.info("  " + "-" * 45)
    for w in words_to_show:
        if w in original and w in shuffled:
            orig_cat = original[w]["cat"]
            shuf_cat = shuffled[w]["cat"]
            match = "✓ SAME" if orig_cat == shuf_cat else ""
            logger.info(f"  {w:15s} {orig_cat:10s} {shuf_cat:10s} {match}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate random lexicon control for grammar experiment"
    )
    parser.add_argument("--lexicon", type=str, required=True,
                        help="Path to original lexicon.json")
    parser.add_argument("--output", type=str, required=True,
                        help="Output path for random lexicon")
    parser.add_argument("--seed", type=int, default=99,
                        help="Random seed for permutation (default: 99)")
    parser.add_argument("--verify-corpus", type=str, default=None,
                        help="Corpus to check parse coverage (optional)")
    parser.add_argument("--verify-grammar", action="store_true",
                        help="Also verify grammar parse scores (requires grammar module)")
    parser.add_argument("--show-comparison", action="store_true", default=True,
                        help="Show sample word comparisons")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    # Load original
    logger.info(f"Loading lexicon from {args.lexicon}")
    original = load_lexicon(args.lexicon)
    logger.info(f"Original lexicon: {len(original)} entries")

    # Shuffle
    logger.info(f"Shuffling with seed={args.seed}")
    shuffled = shuffle_lexicon(original, seed=args.seed)

    # Compare
    if args.show_comparison:
        compare_lexicons(original, shuffled)

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(shuffled, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved random lexicon to {output_path}")

    # Verify
    if args.verify_corpus:
        grammar = None
        if args.verify_grammar:
            try:
                from src.grammar.pcfg import build_default_grammar
                grammar = build_default_grammar()
                logger.info("Loaded grammar for parse verification")
            except ImportError:
                logger.warning("Could not load grammar, skipping parse verification")

        report = verify_parse_coverage(shuffled, args.verify_corpus, grammar=grammar)

        # Save verification report
        report_path = output_path.with_suffix(".verification.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Saved verification report to {report_path}")


if __name__ == "__main__":
    main()
