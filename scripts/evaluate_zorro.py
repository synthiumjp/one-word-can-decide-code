"""
Zorro Evaluation Harness - Batched Version (Fixed Tokenizer)

Evaluates BabyBERTa on the Zorro grammar benchmark.
- Loads all 23 paradigms from data/zorro/
- Scores minimal pairs: P(grammatical) > P(ungrammatical)
- Reports per-paradigm and overall accuracy

Uses PreTrainedTokenizerFast with correct special tokens ([CLS], [SEP], etc.)
and batched PLL computation for ~20x speedup over single-token version.

Usage:
    py -3.12 scripts/evaluate_zorro.py --model-path results/constrained_grid/lambda_0.001_seed_42/final_model
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import torch
from transformers import PreTrainedTokenizerFast, RobertaForMaskedLM
from tqdm import tqdm


# ============================================================================
# Tokenizer Loading
# ============================================================================

def find_tokenizer(model_path: Path, tokenizer_path: Optional[str] = None) -> PreTrainedTokenizerFast:
    """
    Load tokenizer with correct special tokens for BabyBERTa.
    
    Auto-detects tokenizer.json from common locations:
    1. Explicit --tokenizer-path
    2. {model_path}/tokenizer.json (saved with model)
    3. {model_path}/../tokenizer/tokenizer.json (baseline layout)
    """
    if tokenizer_path:
        tok_file = tokenizer_path
    else:
        candidates = [
            model_path / "tokenizer.json",
            model_path.parent / "tokenizer" / "tokenizer.json",
        ]
        tok_file = None
        for c in candidates:
            if c.exists():
                tok_file = str(c)
                break
        if tok_file is None:
            raise FileNotFoundError(
                f"Could not find tokenizer.json. Searched:\n"
                + "\n".join(f"  {c}" for c in candidates)
            )

    print(f"Loading tokenizer from {tok_file}")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=tok_file,
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        pad_token="[PAD]",
        unk_token="[UNK]",
    )
    print(f"  Vocab size: {tokenizer.vocab_size}, test: {tokenizer.tokenize('the dog runs')}")
    return tokenizer


# ============================================================================
# Zorro Data Loading
# ============================================================================

def get_zorro_paradigms(zorro_dir: Path) -> list[Path]:
    """Get all Zorro paradigm files."""
    sentences_dir = zorro_dir / "Zorro" / "sentences" / "babyberta"
    if not sentences_dir.exists():
        raise FileNotFoundError(f"Zorro sentences directory not found: {sentences_dir}")

    paradigm_files = sorted(sentences_dir.glob("*.txt"))
    print(f"Found {len(paradigm_files)} Zorro paradigms")
    return paradigm_files


def load_minimal_pairs(paradigm_file: Path) -> list[tuple[str, str]]:
    """
    Load minimal pairs from a Zorro paradigm file.

    Odd lines (1-indexed) are ungrammatical, even lines are grammatical.
    Returns list of (grammatical, ungrammatical) pairs.
    """
    with open(paradigm_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines()]

    pairs = []
    for i in range(0, len(lines) - 1, 2):
        ungrammatical = lines[i]
        grammatical = lines[i + 1]
        pairs.append((grammatical, ungrammatical))

    return pairs


# ============================================================================
# Batched Scoring
# ============================================================================

class ZorroScorer:
    """Score sentences using masked language model pseudo-likelihood (batched)."""

    def __init__(
        self,
        model: RobertaForMaskedLM,
        tokenizer: PreTrainedTokenizerFast,
        device: torch.device,
        pll_batch_size: int = 64,
    ):
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.pll_batch_size = pll_batch_size

        self.mask_token_id = tokenizer.mask_token_id
        self.pad_token_id = tokenizer.pad_token_id
        self.cls_token_id = tokenizer.cls_token_id
        self.sep_token_id = tokenizer.sep_token_id

        self.special_tokens = {self.cls_token_id, self.sep_token_id, self.pad_token_id}

    def compute_pseudo_log_likelihood(self, sentence: str) -> float:
        """
        Compute pseudo-log-likelihood (PLL) of a sentence using batched masking.

        PLL = sum_{i} log P(x_i | x_{\\i})

        Creates all masked copies at once and processes in sub-batches.
        """
        encoding = self.tokenizer(
            sentence,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=128,
        )
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        score_positions = [
            i for i in range(len(input_ids))
            if input_ids[i].item() not in self.special_tokens
        ]

        if not score_positions:
            return float("-inf")

        n_positions = len(score_positions)
        original_tokens = [input_ids[pos].item() for pos in score_positions]

        # Create batch of masked copies
        masked_batch = input_ids.unsqueeze(0).repeat(n_positions, 1)
        attn_batch = attention_mask.unsqueeze(0).repeat(n_positions, 1)

        for idx, pos in enumerate(score_positions):
            masked_batch[idx, pos] = self.mask_token_id

        total_log_prob = 0.0

        with torch.no_grad():
            for start in range(0, n_positions, self.pll_batch_size):
                end = min(start + self.pll_batch_size, n_positions)
                batch_ids = masked_batch[start:end].to(self.device)
                batch_attn = attn_batch[start:end].to(self.device)

                outputs = self.model(
                    input_ids=batch_ids,
                    attention_mask=batch_attn,
                )
                logits = outputs.logits

                for i in range(end - start):
                    pos = score_positions[start + i]
                    token_id = original_tokens[start + i]
                    log_probs = torch.log_softmax(logits[i, pos, :], dim=-1)
                    total_log_prob += log_probs[token_id].item()

        return total_log_prob

    def score_minimal_pair(
        self,
        grammatical: str,
        ungrammatical: str,
    ) -> tuple[bool, float, float]:
        """Score a minimal pair. Returns (correct, gram_score, ungram_score)."""
        gram_score = self.compute_pseudo_log_likelihood(grammatical)
        ungram_score = self.compute_pseudo_log_likelihood(ungrammatical)
        correct = gram_score > ungram_score
        return correct, gram_score, ungram_score


def evaluate_paradigm(
    scorer: ZorroScorer,
    paradigm_file: Path,
    verbose: bool = False,
) -> dict:
    """Evaluate a single Zorro paradigm."""
    paradigm_name = paradigm_file.stem
    pairs = load_minimal_pairs(paradigm_file)

    correct = 0
    total = len(pairs)
    results = []

    for grammatical, ungrammatical in tqdm(
        pairs,
        desc=f"  {paradigm_name}",
        disable=not verbose,
        leave=False,
    ):
        is_correct, gram_score, ungram_score = scorer.score_minimal_pair(
            grammatical, ungrammatical
        )
        if is_correct:
            correct += 1

        results.append({
            "grammatical": grammatical,
            "ungrammatical": ungrammatical,
            "grammatical_score": gram_score,
            "ungrammatical_score": ungram_score,
            "correct": is_correct,
        })

    accuracy = correct / total if total > 0 else 0.0

    return {
        "paradigm": paradigm_name,
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "results": results,
    }


# ============================================================================
# Main Evaluation
# ============================================================================

def run_evaluation(
    model_path: Path,
    zorro_dir: Path,
    tokenizer: PreTrainedTokenizerFast,
    output_path: Optional[Path] = None,
    verbose: bool = True,
) -> dict:
    """Run full Zorro evaluation."""
    print(f"Loading model from {model_path}...")

    model = RobertaForMaskedLM.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    scorer = ZorroScorer(model, tokenizer, device)
    paradigm_files = get_zorro_paradigms(zorro_dir)

    print("\nEvaluating paradigms...")
    paradigm_results = []
    total_correct = 0
    total_pairs = 0

    for paradigm_file in tqdm(paradigm_files, desc="Paradigms"):
        result = evaluate_paradigm(scorer, paradigm_file, verbose=False)
        paradigm_results.append(result)
        total_correct += result["correct"]
        total_pairs += result["total"]

        print(
            f"  {result['paradigm']}: {result['accuracy']*100:.1f}% "
            f"({result['correct']}/{result['total']})"
        )

    overall_accuracy = total_correct / total_pairs if total_pairs > 0 else 0.0

    # Organize by phenomenon
    phenomena = {}
    for result in paradigm_results:
        parts = result["paradigm"].split("-")
        phenomenon = parts[0]
        if phenomenon not in phenomena:
            phenomena[phenomenon] = {
                "paradigms": [],
                "total_correct": 0,
                "total_pairs": 0,
            }
        phenomena[phenomenon]["paradigms"].append(result["paradigm"])
        phenomena[phenomenon]["total_correct"] += result["correct"]
        phenomena[phenomenon]["total_pairs"] += result["total"]

    for phenomenon in phenomena:
        phenomena[phenomenon]["accuracy"] = (
            phenomena[phenomenon]["total_correct"]
            / phenomena[phenomenon]["total_pairs"]
        )

    full_results = {
        "model_path": str(model_path),
        "overall_accuracy": overall_accuracy,
        "total_correct": total_correct,
        "total_pairs": total_pairs,
        "paradigm_results": [
            {
                "paradigm": r["paradigm"],
                "accuracy": r["accuracy"],
                "correct": r["correct"],
                "total": r["total"],
            }
            for r in paradigm_results
        ],
        "phenomenon_results": {
            k: {
                "accuracy": v["accuracy"],
                "correct": v["total_correct"],
                "total": v["total_pairs"],
                "paradigms": v["paradigms"],
            }
            for k, v in phenomena.items()
        },
    }

    # Print summary
    print("\n" + "=" * 60)
    print("ZORRO EVALUATION RESULTS")
    print("=" * 60)
    print(
        f"\nOverall accuracy: {overall_accuracy*100:.2f}% ({total_correct}/{total_pairs})"
    )

    print("\nPer-phenomenon results:")
    for phenomenon, data in sorted(phenomena.items()):
        print(
            f"  {phenomenon}: {data['accuracy']*100:.1f}% "
            f"({data['total_correct']}/{data['total_pairs']})"
        )

    print("\nPer-paradigm results:")
    for result in paradigm_results:
        print(f"  {result['paradigm']}: {result['accuracy']*100:.1f}%")

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(full_results, f, indent=2)
        print(f"\nResults saved to: {output_path}")

        detailed_path = output_path.with_suffix(".detailed.json")
        detailed_results = {
            **full_results,
            "paradigm_results": paradigm_results,
        }
        with open(detailed_path, "w") as f:
            json.dump(detailed_results, f, indent=2)
        print(f"Detailed results saved to: {detailed_path}")

    return full_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate model on Zorro benchmark")
    parser.add_argument(
        "--model-path", type=str, required=True, help="Path to trained model directory"
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default=None,
        help="Path to tokenizer.json (auto-detected if not set)",
    )
    parser.add_argument(
        "--zorro-dir", type=str, default=None, help="Path to Zorro data directory"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Path to save results JSON"
    )
    args = parser.parse_args()

    script_dir = Path(__file__).parent
    project_dir = script_dir.parent

    model_path = Path(args.model_path)
    zorro_dir = Path(args.zorro_dir) if args.zorro_dir else project_dir / "data" / "zorro"

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = model_path / "zorro_results.json"

    if not model_path.exists():
        print(f"ERROR: Model path not found: {model_path}")
        return 1

    if not zorro_dir.exists():
        print(f"ERROR: Zorro directory not found: {zorro_dir}")
        return 1

    # Load tokenizer with correct special tokens
    tokenizer = find_tokenizer(model_path, args.tokenizer_path)

    # Run evaluation
    results = run_evaluation(model_path, zorro_dir, tokenizer, output_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
