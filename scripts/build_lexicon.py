#!/usr/bin/env python3
"""
Phase 2: Build Lexicon
Run after Phase 1 baseline is confirmed.

Usage:
    python scripts/build_lexicon.py

Requires:
    pip install spacy
    python -m spacy download en_core_web_sm
"""

import sys
import logging
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.grammar.lexicon import LexiconBuilder


def find_corpus():
    """Find the preprocessed CHILDES corpus."""
    candidates = [
        PROJECT_ROOT / "data" / "processed",
        PROJECT_ROOT / "data" / "raw",
        PROJECT_ROOT / "data" / "childes",
        PROJECT_ROOT / "data",
    ]
    
    for path in candidates:
        if path.is_dir():
            txt_files = list(path.glob("*.txt"))
            if txt_files:
                print(f"Found corpus at: {path} ({len(txt_files)} files)")
                return path
    
    # Check for single training file
    for path in candidates:
        for name in ["train.txt", "ao_childes.txt", "childes_train.txt", "corpus.txt"]:
            candidate = path / name
            if candidate.exists():
                print(f"Found corpus at: {candidate}")
                return candidate
    
    print("ERROR: Could not find preprocessed corpus.")
    print("Looked in:", [str(p) for p in candidates])
    print("\nPlease specify path: python scripts/build_lexicon.py --corpus /path/to/corpus")
    sys.exit(1)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=str, default=None)
    parser.add_argument("--min-freq", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "data" / "lexicon"))
    args = parser.parse_args()
    
    corpus_path = args.corpus or find_corpus()
    
    print("=" * 60)
    print("PHASE 2: LEXICON CONSTRUCTION")
    print("=" * 60)
    print(f"Corpus: {corpus_path}")
    print(f"Min frequency: {args.min_freq}")
    print(f"Output: {args.output_dir}")
    print()
    
    builder = LexiconBuilder(min_freq=args.min_freq)
    lexicon = builder.build(str(corpus_path))
    builder.save(args.output_dir)
    
    report = builder.validate()
    print("\n" + "=" * 60)
    print("VALIDATION REPORT")
    print("=" * 60)
    for check in report["checks"]:
        status = check["status"]
        icon = "✓" if status == "PASS" else ("⚠" if status == "WARN" else "✗")
        detail = f" (actual: {check.get('actual', '')})" if "actual" in check else ""
        print(f"  {icon} {check['check']}{detail}")
    
    print(f"\nTotal entries: {report['total_entries']}")
    print()
    print("NEXT STEPS:")
    print("  1. Review data/lexicon/top500_for_review.tsv (human gate)")
    print("  2. Review data/lexicon/ambiguous_words.json")
    print("  3. Once approved, proceed to Phase 3 (differentiable grammar)")


if __name__ == "__main__":
    main()
