"""
Deterministic subsampling of AO-CHILDES training data for sample efficiency experiments.

Creates 25% and 50% subsets by sampling at the document/conversation level
(preserving utterance boundaries) using a deterministic seed.

The subsampling seed is fixed (42) and independent of the training seed,
ensuring all models at a given data fraction train on the exact same subset.

Usage:
    py -3.12 scripts/subsample_childes.py --create-all
    py -3.12 scripts/subsample_childes.py --data-fraction 0.25 --output-dir data/subsampled/childes_25pct
    py -3.12 scripts/subsample_childes.py --verify

After subsampling, point train_babyberta.py / train_constrained.py at the
subsampled file via --data-path:
    py -3.12 scripts/train_babyberta.py --data-path data/subsampled/childes_25pct/ao-childes.txt ...
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path


# ============================================================================
# Configuration
# ============================================================================

SUBSAMPLE_SEED = 42  # Fixed seed for reproducible subsampling (NOT training seed)

# Resolve project paths
_script_dir = Path(__file__).resolve().parent
_project_dir = _script_dir.parent

# Default data location (matches train_constrained.py default)
DEFAULT_DATA_PATH = _project_dir / "data" / "raw" / "ao-childes.txt"

# Default output base
DEFAULT_OUTPUT_BASE = _project_dir / "data" / "subsampled"


# ============================================================================
# Data loading (standalone — no dependency on train_babyberta.py)
# ============================================================================

def load_utterances(data_path: Path) -> list[str]:
    """
    Load AO-CHILDES utterances from text file.
    Returns list of non-empty lines (utterances), preserving blank lines
    as empty strings for boundary detection.
    """
    if not data_path.exists():
        print(f"ERROR: Data file not found: {data_path}")
        sys.exit(1)

    with open(data_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    print(f"Loaded {len(lines):,} raw lines from {data_path}")
    return lines


# ============================================================================
# Document boundary detection
# ============================================================================

def detect_document_boundaries(lines: list[str]) -> list[list[int]]:
    """
    Detect document/conversation boundaries in AO-CHILDES data.

    Strategy (in priority order):
    1. Blank lines: If blank lines exist, they separate documents/sessions.
       This is the natural boundary in processed CHILDES files.
    2. Fallback: If no blank lines found, chunk into groups of ~50 utterances.

    Returns:
        List of "documents", each a list of line indices (into `lines`)
        containing only non-empty utterances.
    """
    # First pass: check for blank line separators
    blank_indices = []
    non_empty_count = 0
    for i, line in enumerate(lines):
        if line.strip() == "":
            blank_indices.append(i)
        else:
            non_empty_count += 1

    if blank_indices:
        # --- Strategy 1: Use blank lines as document boundaries ---
        documents = []
        current_doc = []

        for i, line in enumerate(lines):
            if line.strip() == "":
                # Blank line = boundary
                if current_doc:
                    documents.append(current_doc)
                    current_doc = []
            else:
                current_doc.append(i)

        # Don't drop the last document
        if current_doc:
            documents.append(current_doc)

        # Filter out any empty documents (shouldn't happen, but be safe)
        documents = [d for d in documents if d]

        print(f"  Boundary detection: blank lines ({len(blank_indices):,} found)")
        print(f"  Documents: {len(documents):,}")
        doc_sizes = [len(d) for d in documents]
        print(f"  Document sizes: min={min(doc_sizes)}, max={max(doc_sizes)}, "
              f"mean={sum(doc_sizes)/len(doc_sizes):.1f}, median={sorted(doc_sizes)[len(doc_sizes)//2]}")

    else:
        # --- Strategy 2: Fixed-size chunking (fallback) ---
        CHUNK_SIZE = 50
        print(f"  Boundary detection: no blank lines found, using {CHUNK_SIZE}-utterance chunks")

        # Collect non-empty line indices
        non_empty_indices = [i for i, line in enumerate(lines) if line.strip()]

        documents = []
        for start in range(0, len(non_empty_indices), CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, len(non_empty_indices))
            documents.append(non_empty_indices[start:end])

        print(f"  Documents: {len(documents):,} (chunks of ~{CHUNK_SIZE})")

    # Summary stats
    total_utterances = sum(len(d) for d in documents)
    total_words = sum(
        len(lines[idx].split()) for d in documents for idx in d
    )
    print(f"  Total utterances across documents: {total_utterances:,}")
    print(f"  Total words: ~{total_words:,}")

    return documents


# ============================================================================
# Subsampling
# ============================================================================

def subsample_documents(
    documents: list[list[int]],
    fraction: float,
    seed: int = SUBSAMPLE_SEED,
) -> list[list[int]]:
    """
    Select a fraction of documents using deterministic random sampling.

    Documents are shuffled with a fixed seed, then the first N are selected.
    Selected documents are returned in their original corpus order.
    """
    n_select = max(1, round(len(documents) * fraction))

    rng = random.Random(seed)
    indices = list(range(len(documents)))
    rng.shuffle(indices)
    selected_indices = sorted(indices[:n_select])

    selected = [documents[i] for i in selected_indices]
    print(f"  Selected {len(selected):,}/{len(documents):,} documents "
          f"({len(selected)/len(documents)*100:.1f}%)")

    return selected


def extract_utterances(lines: list[str], documents: list[list[int]]) -> list[str]:
    """Extract utterance text for selected documents, preserving corpus order."""
    result = []
    for doc in documents:
        for idx in doc:
            text = lines[idx].rstrip("\n")
            if text.strip():  # skip any empty lines
                result.append(text)
    return result


def compute_checksum(texts: list[str]) -> str:
    """MD5 checksum of text list for verification."""
    h = hashlib.md5()
    for t in texts:
        h.update(t.encode("utf-8"))
    return h.hexdigest()


# ============================================================================
# Saving — produces a file that load_childes_data() can read directly
# ============================================================================

def save_subsampled_data(
    texts: list[str],
    output_dir: Path,
    fraction: float,
    full_utterance_count: int,
    full_word_count: int,
    extra_meta: dict,
):
    """
    Save subsampled data as ao-childes.txt (same format as the original).
    This means train_babyberta.py and train_constrained.py just need
    --data-path pointed at this file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save as ao-childes.txt so the path convention is obvious
    data_file = output_dir / "ao-childes.txt"
    with open(data_file, "w", encoding="utf-8") as f:
        for text in texts:
            f.write(text + "\n")

    sub_word_count = sum(len(t.split()) for t in texts)

    # Save metadata for reproducibility
    meta = {
        "fraction": fraction,
        "subsample_seed": SUBSAMPLE_SEED,
        "full_corpus_utterances": full_utterance_count,
        "full_corpus_words_approx": full_word_count,
        "subsampled_utterances": len(texts),
        "subsampled_words_approx": sub_word_count,
        "actual_fraction_utterances": round(len(texts) / full_utterance_count, 4),
        "actual_fraction_words": round(sub_word_count / full_word_count, 4) if full_word_count > 0 else 0,
        "checksum_md5": compute_checksum(texts),
        "data_file": str(data_file),
        **extra_meta,
    }

    meta_file = output_dir / "subsample_metadata.json"
    with open(meta_file, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Saved: {data_file} ({len(texts):,} utterances, ~{sub_word_count:,} words)")
    print(f"  Metadata: {meta_file}")
    return meta


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Deterministic subsampling of AO-CHILDES for Experiment 4 (H2)"
    )
    parser.add_argument("--data-path", type=str, default=None,
                        help=f"Path to full ao-childes.txt (default: {DEFAULT_DATA_PATH})")
    parser.add_argument("--data-fraction", type=float,
                        help="Fraction of data to keep (e.g. 0.25, 0.50)")
    parser.add_argument("--output-dir", type=str,
                        help="Directory to save subsampled data")
    parser.add_argument("--create-all", action="store_true",
                        help="Create both 25%% and 50%% subsets at once")
    parser.add_argument("--verify", action="store_true",
                        help="Verify existing subsampled datasets are reproducible")
    args = parser.parse_args()

    data_path = Path(args.data_path) if args.data_path else DEFAULT_DATA_PATH

    # Load full corpus
    print("=" * 60)
    print("AO-CHILDES Subsampling for Sample Efficiency (Experiment 4)")
    print("=" * 60)
    print(f"\nLoading: {data_path}")
    lines = load_utterances(data_path)

    # Detect boundaries
    print("\nDetecting document boundaries...")
    documents = detect_document_boundaries(lines)

    # Count full corpus stats
    full_utterance_count = sum(len(d) for d in documents)
    full_word_count = sum(len(lines[idx].split()) for d in documents for idx in d)

    if args.verify:
        print("\n--- Verification Mode ---")
        for frac_label, frac in [("childes_25pct", 0.25), ("childes_50pct", 0.50)]:
            check_dir = DEFAULT_OUTPUT_BASE / frac_label
            meta_file = check_dir / "subsample_metadata.json"
            if not meta_file.exists():
                print(f"  {frac_label}: NOT FOUND at {meta_file}")
                continue

            with open(meta_file) as f:
                saved_meta = json.load(f)

            # Regenerate and compare checksums
            selected = subsample_documents(documents, frac)
            regen_texts = extract_utterances(lines, selected)
            regen_checksum = compute_checksum(regen_texts)

            match = regen_checksum == saved_meta["checksum_md5"]
            status = "MATCH" if match else "MISMATCH"
            print(f"  {frac_label}: {status}")
            print(f"    saved:  {saved_meta['checksum_md5'][:16]}... ({saved_meta['subsampled_utterances']:,} utterances)")
            print(f"    regen:  {regen_checksum[:16]}... ({len(regen_texts):,} utterances)")
        return

    if args.create_all:
        for frac, label in [(0.25, "childes_25pct"), (0.50, "childes_50pct")]:
            out_dir = DEFAULT_OUTPUT_BASE / label
            print(f"\n--- Creating {int(frac*100)}% subset ---")
            selected = subsample_documents(documents, frac)
            sub_texts = extract_utterances(lines, selected)
            save_subsampled_data(
                sub_texts, out_dir, frac,
                full_utterance_count, full_word_count,
                {"n_documents_selected": len(selected), "n_documents_total": len(documents)},
            )
        print("\nDone. Verify with: py -3.12 scripts/subsample_childes.py --verify")

    else:
        if not args.data_fraction or not args.output_dir:
            parser.error("Provide --create-all OR both --data-fraction and --output-dir")

        frac = args.data_fraction
        out_dir = Path(args.output_dir)
        print(f"\n--- Creating {int(frac*100)}% subset ---")
        selected = subsample_documents(documents, frac)
        sub_texts = extract_utterances(lines, selected)
        save_subsampled_data(
            sub_texts, out_dir, frac,
            full_utterance_count, full_word_count,
            {"n_documents_selected": len(selected), "n_documents_total": len(documents)},
        )
        print("\nDone. Verify with: py -3.12 scripts/subsample_childes.py --verify")


if __name__ == "__main__":
    main()
