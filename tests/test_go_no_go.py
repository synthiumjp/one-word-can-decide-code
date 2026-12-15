"""
Phase 3: Go/No-Go Test Suite (v2)
tests/test_go_no_go.py

Uses the v2 inside algorithm with initial_scores parameter
for clean gradient flow testing.

Run: py -3.12 tests/test_go_no_go.py
"""

import sys
import time
import random
import traceback
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.grammar.pcfg import build_toy_grammar, build_toy_lexicon
from src.grammar.inside_outside import DifferentiableInsideAlgorithm


def setup():
    grammar = build_toy_grammar()
    lexicon = build_toy_lexicon()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inside = DifferentiableInsideAlgorithm(grammar, lexicon, device=device)
    return grammar, lexicon, inside, device


def generate_random_sentences(lexicon, n=1000):
    by_cat = {}
    for word, cat in lexicon.items():
        by_cat.setdefault(cat, []).append(word)

    templates = [
        ["Det", "N", "V_intrans"],
        ["Det", "Adj", "N", "V_intrans"],
        ["Det", "N", "V_trans", "Det", "N"],
        ["Det", "Adj", "N", "V_trans", "Det", "N"],
        ["Det", "N", "V_trans", "Det", "Adj", "N"],
        ["Det", "Adj", "N", "V_trans", "Det", "Adj", "N"],
    ]

    sentences = []
    for _ in range(n):
        template = random.choice(templates)
        words = [random.choice(by_cat[cat]) for cat in template]
        sentences.append(" ".join(words))
    return sentences


# ============================================================
# Tests
# ============================================================

def test_discrimination(inside):
    pairs = [
        ("the big dog runs", "dog the runs"),
        ("a cat sees the mouse", "the dog sees"),
        ("the happy bird eats a small fish", "a the cat runs"),
        ("the dog runs", "dog runs the"),
        ("a big cat sleeps", "big a cat sleeps"),
        ("the mouse sees a bird", "sees the mouse a bird"),
        ("my fast dog chases the cat", "the chases dog cat the"),
        ("her old cat sleeps", "cat her old sleeps"),
        ("the ball hits a tree", "hits the ball tree a"),
        ("some good fish swims", "fish some good swims"),
        ("the dog sees the cat", "the sees dog the cat"),
        ("a small bird flies", "a small flies bird"),
        ("the house reads a book", "reads the house book a"),
        ("his red car walks", "his walks red car"),
        ("our big tree falls", "big our tree falls"),
        ("the happy mouse jumps", "happy the mouse jumps"),
        ("a fast fish swims", "fast a fish swims"),
        ("the good book reads", "good the book reads"),
        ("some old house sits", "old some house sits"),
        ("your slow cat sleeps", "slow your cat sleeps"),
    ]

    correct = 0
    for gram, ungram in pairs:
        g = inside.score_sentence(gram).item()
        u = inside.score_sentence(ungram).item()
        if g > u:
            correct += 1

    accuracy = correct / len(pairs)
    return {
        "criterion": "1. Discrimination",
        "threshold": ">= 90%",
        "result": f"{accuracy * 100:.1f}% ({correct}/{len(pairs)})",
        "passed": accuracy >= 0.90,
    }


def test_gradient_flow(inside):
    """
    Test gradient flow by providing learnable initial_scores
    to the inside algorithm and checking gradients propagate.
    """
    words = "the big dog runs".split()
    n = len(words)

    # Learnable parameter simulating LM output
    token_logits = torch.randn(n, inside.num_nts, requires_grad=True, device=inside.device)
    init_scores = torch.log_softmax(token_logits, dim=-1)

    score = inside.compute_inside(words, initial_scores=init_scores)
    loss = -score
    loss.backward()

    grad = token_logits.grad
    has_grad = grad is not None
    max_grad = grad.abs().max().item() if has_grad else 0.0

    return {
        "criterion": "2. Gradient flow",
        "threshold": "|grad| > 1e-8",
        "result": f"max |grad| = {max_grad:.2e}" if has_grad else "No gradient",
        "passed": has_grad and max_grad > 1e-8,
    }


def test_gradient_magnitude(inside):
    """Test gradient magnitudes are in reasonable range."""
    words = "the big dog sees a small cat".split()
    n = len(words)

    token_logits = torch.randn(n, inside.num_nts, requires_grad=True, device=inside.device)
    init_scores = torch.log_softmax(token_logits, dim=-1)

    score = inside.compute_inside(words, initial_scores=init_scores)
    loss = -score
    loss.backward()

    grad = token_logits.grad
    has_grad = grad is not None
    if has_grad:
        max_grad = grad.abs().max().item()
        nonzero = grad[grad.abs() > 0]
        min_nonzero = nonzero.abs().min().item() if len(nonzero) > 0 else 0
        in_range = 1e-6 < max_grad < 1e2
    else:
        max_grad = min_nonzero = 0
        in_range = False

    return {
        "criterion": "3. Gradient magnitude",
        "threshold": "1e-6 < |grad| < 1e2",
        "result": f"max={max_grad:.2e}, min_nonzero={min_nonzero:.2e}",
        "passed": in_range,
    }


def test_speed_single(inside):
    test_sentences = [
        "the big dog runs",
        "a cat sees the mouse",
        "the happy bird eats a small fish",
        "the dog sees a cat",
        "a big red ball sits",
    ]

    # Warmup
    for s in test_sentences:
        inside.score_sentence(s)

    times = []
    for s in test_sentences:
        start = time.perf_counter()
        for _ in range(10):
            inside.score_sentence(s)
        elapsed = (time.perf_counter() - start) / 10
        times.append(elapsed * 1000)

    avg_ms = sum(times) / len(times)
    max_ms = max(times)

    return {
        "criterion": "4. Speed (single)",
        "threshold": "< 100ms per sentence",
        "result": f"avg={avg_ms:.1f}ms, max={max_ms:.1f}ms",
        "passed": max_ms < 100,
    }


def test_speed_batch(inside, lexicon):
    sentences = generate_random_sentences(lexicon, n=32)

    # Warmup
    inside.score_batch(sentences[:8])

    start = time.perf_counter()
    for _ in range(5):
        inside.score_batch(sentences)
    elapsed = (time.perf_counter() - start) / 5

    ms_per_sent = (elapsed * 1000) / len(sentences)

    return {
        "criterion": "5. Speed (batch)",
        "threshold": "< 10ms per sentence (batch of 32)",
        "result": f"{ms_per_sent:.1f}ms/sentence ({elapsed * 1000:.0f}ms total for 32)",
        "passed": ms_per_sent < 10,
    }


def test_memory(inside, lexicon):
    if not torch.cuda.is_available():
        return {
            "criterion": "6. Memory",
            "threshold": "< 2GB GPU memory",
            "result": "SKIPPED (no GPU)",
            "passed": True,
        }

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    sentences = generate_random_sentences(lexicon, n=32)
    baseline_mem = torch.cuda.memory_allocated() / (1024 ** 3)
    inside.score_batch(sentences)
    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
    used = peak_mem - baseline_mem

    return {
        "criterion": "6. Memory",
        "threshold": "< 2GB GPU memory",
        "result": f"{used:.3f}GB used (peak {peak_mem:.3f}GB)",
        "passed": used < 2.0,
    }


def test_stability(inside, lexicon):
    sentences = generate_random_sentences(lexicon, n=1000)

    nan_count = 0
    inf_count = 0
    valid_count = 0

    for sent in sentences:
        val = inside.score_sentence(sent).item()
        if val != val:
            nan_count += 1
        elif val == float("inf"):
            inf_count += 1
        else:
            valid_count += 1  # -inf is OK (unparseable)

    return {
        "criterion": "7. Numerical stability",
        "threshold": "No NaN/+Inf in 1000 sentences",
        "result": f"NaN={nan_count}, +Inf={inf_count}, valid={valid_count}",
        "passed": nan_count == 0 and inf_count == 0,
    }


# ============================================================
# Runner
# ============================================================

def run_all_tests():
    print("=" * 70)
    print("PHASE 3: GO/NO-GO CRITERIA (Appendix C) - v2")
    print("=" * 70)

    grammar, lexicon, inside, device = setup()
    print(f"Device: {device}")
    print(f"Grammar: {len(grammar.rules)} rules, {len(grammar.nonterminals)} nonterminals")
    print(f"Lexicon: {len(lexicon)} words")
    print()

    results = []
    tests = [
        ("1", lambda: test_discrimination(inside)),
        ("2", lambda: test_gradient_flow(inside)),
        ("3", lambda: test_gradient_magnitude(inside)),
        ("4", lambda: test_speed_single(inside)),
        ("5", lambda: test_speed_batch(inside, lexicon)),
        ("6", lambda: test_memory(inside, lexicon)),
        ("7", lambda: test_stability(inside, lexicon)),
    ]

    for test_id, test_fn in tests:
        try:
            result = test_fn()
        except Exception as e:
            result = {
                "criterion": f"{test_id}. ERROR",
                "threshold": "N/A",
                "result": f"Exception: {e}",
                "passed": False,
            }
            traceback.print_exc()

        results.append(result)
        icon = "✓" if result["passed"] else "✗"
        print(f"  {icon} {result['criterion']}")
        print(f"    Threshold: {result['threshold']}")
        print(f"    Result:    {result['result']}")
        print()

    # Decision
    print("=" * 70)
    print("DECISION")
    print("=" * 70)

    critical_pass = all(results[i]["passed"] for i in range(4))
    all_pass = all(r["passed"] for r in results)

    if all_pass:
        print("  ★ GO: All 7 criteria pass. Proceed to Phase 4.")
        decision = "GO"
    elif critical_pass:
        print("  ◆ CONDITIONAL GO: Criteria 1-4 pass, 5-7 marginal.")
        print("    Recommend: 1 extra week optimization before Phase 4.")
        decision = "CONDITIONAL_GO"
    else:
        failed = [results[i]["criterion"] for i in range(4) if not results[i]["passed"]]
        print(f"  ✗ NO-GO: Critical criteria failed: {', '.join(failed)}")
        print("    Pivot to Architecture A1 (output filtering).")
        decision = "NO_GO"

    print()
    return decision, results


if __name__ == "__main__":
    decision, results = run_all_tests()
    sys.exit(0 if decision in ("GO", "CONDITIONAL_GO") else 1)
