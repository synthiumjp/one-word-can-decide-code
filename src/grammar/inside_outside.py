"""
Phase 3: Differentiable Inside Algorithm (v3 - vectorized)
src/grammar/inside_outside.py

Computes P(sentence | grammar) using the CKY-style inside algorithm,
implemented with PyTorch tensors so gradients flow back through the
computation.

v3: Vectorized rule application using scatter_reduce / index operations.
Eliminates Python loops over nonterminals for ~5-10x speedup.

L = L_MLM + lambda * L_grammar
L_grammar = -log(P(sentence | grammar))
"""

import json
import logging
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Large negative value used instead of -inf to keep tensors differentiable
LOG_ZERO = -1e9


class DifferentiableInsideAlgorithm:
    """
    Differentiable CKY inside algorithm for computing P(sentence | PCFG).

    v3: Vectorized - no Python loops over nonterminals or rules.
    All rule applications use batched tensor indexing and scatter operations.
    """

    def __init__(self, grammar, lexicon_map: dict, device: str = "cpu",
                 unary_mode: str = "legacy"):
        """
        unary_mode:
            "legacy"  - the behaviour of every run up to and including Phase 1A.
                        Each unary rule is added on each of five passes, so a
                        unary rule with probability p contributes 5p. Scores are
                        not probabilities under the stated grammar.
            "correct" - exact unary closure. Scores are log probabilities under
                        the stated grammar.
        """
        if unary_mode not in ("legacy", "correct"):
            raise ValueError(f"unary_mode must be 'legacy' or 'correct', got {unary_mode!r}")
        self.unary_mode = unary_mode
        self.grammar = grammar
        self.lexicon_map = lexicon_map
        self.device = torch.device(device)

        # Build nonterminal index
        self.nt_to_idx = grammar.get_nonterminal_index()
        self.idx_to_nt = {v: k for k, v in self.nt_to_idx.items()}
        self.num_nts = len(self.nt_to_idx)

        # Start symbol index
        self.start_idx = self.nt_to_idx[grammar.start_symbol]

        # Precompute rule tensors
        self._build_rule_tensors()

        # Precompute scatter indices for vectorized rule application
        self._build_scatter_indices()

        # Exact unary closure (used only when unary_mode == "correct")
        self.log_unary_closure = self._build_unary_closure() if unary_mode == "correct" else None

    def _build_rule_tensors(self):
        """Convert grammar rules to tensor form."""
        binary_rules = []
        unary_rules = []

        for rule in self.grammar.rules:
            if rule.is_binary:
                A = self.nt_to_idx.get(rule.lhs)
                B = self.nt_to_idx.get(rule.rhs[0])
                C = self.nt_to_idx.get(rule.rhs[1])
                if A is not None and B is not None and C is not None:
                    binary_rules.append((A, B, C, rule.log_prob))
            elif rule.is_unary:
                A = self.nt_to_idx.get(rule.lhs)
                B = self.nt_to_idx.get(rule.rhs[0])
                if A is not None and B is not None:
                    unary_rules.append((A, B, rule.log_prob))

        if binary_rules:
            br = torch.tensor(binary_rules, dtype=torch.float32, device=self.device)
            self.binary_A = br[:, 0].long()
            self.binary_B = br[:, 1].long()
            self.binary_C = br[:, 2].long()
            self.binary_log_probs = br[:, 3]
            self.num_binary = len(binary_rules)
        else:
            self.num_binary = 0

        if unary_rules:
            ur = torch.tensor(unary_rules, dtype=torch.float32, device=self.device)
            self.unary_A = ur[:, 0].long()
            self.unary_B = ur[:, 1].long()
            self.unary_log_probs = ur[:, 2]
            self.num_unary = len(unary_rules)
        else:
            self.num_unary = 0

    def _build_scatter_indices(self):
        """
        Precompute indices for vectorized logsumexp-by-parent.

        For binary rules: group rule indices by parent nonterminal A.
        For unary rules: same grouping.

        We store:
        - binary_parent_starts[A]: start index in sorted rule array
        - binary_parent_counts[A]: number of rules with parent A
        - binary_sorted_idx: rule indices sorted by parent A

        This allows us to use a single segment-based logsumexp
        instead of looping over nonterminals.
        """
        if self.num_binary > 0:
            # Sort binary rules by parent A
            sorted_idx = torch.argsort(self.binary_A)
            self.binary_sorted_idx = sorted_idx
            self.binary_A_sorted = self.binary_A[sorted_idx]
            self.binary_B_sorted = self.binary_B[sorted_idx]
            self.binary_C_sorted = self.binary_C[sorted_idx]
            self.binary_log_probs_sorted = self.binary_log_probs[sorted_idx]

            # Compute segment boundaries
            # For each nonterminal, find start and count in sorted array
            self.binary_parent_starts = torch.zeros(self.num_nts, dtype=torch.long, device=self.device)
            self.binary_parent_counts = torch.zeros(self.num_nts, dtype=torch.long, device=self.device)
            for i in range(len(sorted_idx)):
                A = self.binary_A_sorted[i].item()
                self.binary_parent_counts[A] += 1
            cumsum = 0
            for A in range(self.num_nts):
                self.binary_parent_starts[A] = cumsum
                cumsum += self.binary_parent_counts[A].item()

            # Max rules per parent (for padding)
            self.binary_max_rules_per_parent = self.binary_parent_counts.max().item()

            # Build padded index tensor: (num_nts, max_rules_per_parent)
            # Each row contains indices into the sorted rule array, padded with 0
            self.binary_rule_indices = torch.zeros(
                self.num_nts, self.binary_max_rules_per_parent,
                dtype=torch.long, device=self.device
            )
            self.binary_rule_mask = torch.zeros(
                self.num_nts, self.binary_max_rules_per_parent,
                dtype=torch.bool, device=self.device
            )
            for A in range(self.num_nts):
                start = self.binary_parent_starts[A].item()
                count = self.binary_parent_counts[A].item()
                if count > 0:
                    self.binary_rule_indices[A, :count] = torch.arange(start, start + count, device=self.device)
                    self.binary_rule_mask[A, :count] = True

        if self.num_unary > 0:
            # Same for unary rules
            sorted_idx = torch.argsort(self.unary_A)
            self.unary_sorted_idx = sorted_idx
            self.unary_A_sorted = self.unary_A[sorted_idx]
            self.unary_B_sorted = self.unary_B[sorted_idx]
            self.unary_log_probs_sorted = self.unary_log_probs[sorted_idx]

            self.unary_parent_starts = torch.zeros(self.num_nts, dtype=torch.long, device=self.device)
            self.unary_parent_counts = torch.zeros(self.num_nts, dtype=torch.long, device=self.device)
            for i in range(len(sorted_idx)):
                A = self.unary_A_sorted[i].item()
                self.unary_parent_counts[A] += 1
            cumsum = 0
            for A in range(self.num_nts):
                self.unary_parent_starts[A] = cumsum
                cumsum += self.unary_parent_counts[A].item()

            self.unary_max_rules_per_parent = self.unary_parent_counts.max().item()

            self.unary_rule_indices = torch.zeros(
                self.num_nts, self.unary_max_rules_per_parent,
                dtype=torch.long, device=self.device
            )
            self.unary_rule_mask = torch.zeros(
                self.num_nts, self.unary_max_rules_per_parent,
                dtype=torch.bool, device=self.device
            )
            for A in range(self.num_nts):
                start = self.unary_parent_starts[A].item()
                count = self.unary_parent_counts[A].item()
                if count > 0:
                    self.unary_rule_indices[A, :count] = torch.arange(start, start + count, device=self.device)
                    self.unary_rule_mask[A, :count] = True

    def _build_unary_closure(self) -> torch.Tensor:
        """
        Log of the matrix C = I + U + U^2 + ... where U[A, B] = P(A -> B) over
        unary rules. C[A, B] is the total probability of rewriting A to B by
        zero or more unary steps. The series is finite because the unary rules
        must not form a cycle; a cycle raises an error.
        """
        U = torch.zeros(self.num_nts, self.num_nts, dtype=torch.float64)
        for rule in self.grammar.rules:
            if rule.is_unary:
                A = self.nt_to_idx.get(rule.lhs)
                B = self.nt_to_idx.get(rule.rhs[0])
                if A is not None and B is not None:
                    U[A, B] += float(torch.exp(torch.tensor(rule.log_prob, dtype=torch.float64)))
        closure = torch.eye(self.num_nts, dtype=torch.float64)
        power = torch.eye(self.num_nts, dtype=torch.float64)
        for _ in range(self.num_nts):
            power = power @ U
            closure = closure + power
        if (power @ U).abs().max() > 0:
            raise ValueError("unary rules form a cycle; exact closure is not supported")
        log_closure = torch.where(closure > 0, torch.log(closure),
                                  torch.full_like(closure, LOG_ZERO))
        return log_closure.to(dtype=torch.float32, device=self.device)

    def _apply_binary_rules_vectorized(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """
        Apply all binary rules A -> B C given left and right cell values.

        Args:
            left: (num_nts,) log-probs for left child
            right: (num_nts,) log-probs for right child

        Returns:
            (num_nts,) log-probs for parent nonterminals
        """
        if self.num_binary == 0:
            return torch.full((self.num_nts,), LOG_ZERO, device=self.device)

        # Score all rules at once: rule_score[r] = log_prob[r] + left[B[r]] + right[C[r]]
        rule_scores = (
            self.binary_log_probs_sorted
            + left[self.binary_B_sorted]
            + right[self.binary_C_sorted]
        )  # (num_binary,)

        # Gather scores per parent using padded indices
        # gathered: (num_nts, max_rules_per_parent)
        gathered = rule_scores[self.binary_rule_indices]

        # Mask out padding with LOG_ZERO
        gathered = gathered.masked_fill(~self.binary_rule_mask, LOG_ZERO)

        # Logsumexp per parent
        result = torch.logsumexp(gathered, dim=1)  # (num_nts,)

        return result

    def _apply_unary_to_cell(self, cell: torch.Tensor, max_iter: int = 5) -> torch.Tensor:
        """
        Apply unary rules to a single cell (vectorized, out-of-place).
        """
        if self.num_unary == 0:
            return cell

        if self.unary_mode == "correct":
            # out[A] = log sum_B C[A, B] * exp(cell[B])
            return torch.logsumexp(self.log_unary_closure + cell.unsqueeze(0), dim=1)

        for _ in range(max_iter):
            # Score all unary rules: new_score[r] = log_prob[r] + cell[B[r]]
            rule_scores = self.unary_log_probs_sorted + cell[self.unary_B_sorted]  # (num_unary,)

            # Gather per parent
            gathered = rule_scores[self.unary_rule_indices]  # (num_nts, max_rules)
            gathered = gathered.masked_fill(~self.unary_rule_mask, LOG_ZERO)

            # Logsumexp per parent
            updates = torch.logsumexp(gathered, dim=1)  # (num_nts,)

            # Combine with existing cell values
            new_cell = torch.logaddexp(cell, updates)

            # Check convergence
            diff = (new_cell - cell).abs().max().item()
            cell = new_cell
            if diff < 1e-10:
                break

        return cell

    def _words_to_categories(self, words: list[str]) -> list[str]:
        """Map words to grammar categories using the lexicon."""
        categories = []
        for w in words:
            w_lower = w.lower().strip()
            if w_lower in self.lexicon_map:
                entry = self.lexicon_map[w_lower]
                if isinstance(entry, dict):
                    categories.append(entry.get("cat", "UNK"))
                else:
                    categories.append(str(entry))
            else:
                categories.append("UNK")
        return categories

    def compute_inside(self, words: list[str],
                        initial_scores: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute log P(sentence | grammar) using CKY inside algorithm.

        v3: Vectorized rule application - no Python loops over nonterminals.

        Args:
            words: list of words
            initial_scores: optional tensor of shape (n, num_nts) with log
                           probabilities for each word being each category.
                           If None, uses hard lexicon lookup.

        Returns:
            log_prob: scalar tensor, log P(sentence | grammar)
        """
        n = len(words)
        if n == 0:
            return torch.tensor(float("-inf"), device=self.device)

        categories = self._words_to_categories(words)

        # ---- Initialize chart ----
        chart = {}

        for i in range(n):
            if initial_scores is not None:
                cell = initial_scores[i]  # (num_nts,)
            else:
                vals = [LOG_ZERO] * self.num_nts
                cat = categories[i]
                cat_idx = self.nt_to_idx.get(cat)
                if cat_idx is not None:
                    vals[cat_idx] = 0.0
                if cat == "UNK":
                    for term_cat in self.grammar.terminals:
                        tc_idx = self.nt_to_idx.get(term_cat)
                        if tc_idx is not None:
                            vals[tc_idx] = 0.0
                cell = torch.tensor(vals, device=self.device, dtype=torch.float32)

            cell = self._apply_unary_to_cell(cell)
            chart[(i, i)] = cell

        # ---- Fill chart bottom-up (CKY) ----
        for span_len in range(2, n + 1):
            for i in range(n - span_len + 1):
                j = i + span_len - 1

                contributions = []

                for k in range(i, j):
                    left = chart[(i, k)]
                    right = chart[(k + 1, j)]

                    # Vectorized binary rule application
                    split_contrib = self._apply_binary_rules_vectorized(left, right)
                    contributions.append(split_contrib)

                if contributions:
                    stacked = torch.stack(contributions, dim=0)  # (num_splits, num_nts)
                    cell = torch.logsumexp(stacked, dim=0)       # (num_nts,)
                else:
                    cell = torch.full(
                        (self.num_nts,), LOG_ZERO,
                        device=self.device, dtype=torch.float32,
                    )

                cell = self._apply_unary_to_cell(cell)
                chart[(i, j)] = cell

        return chart[(0, n - 1)][self.start_idx]

    def score_sentence(self, sentence: str,
                        initial_scores: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Score a sentence string."""
        words = sentence.strip().split()
        words = [w for w in words if w not in {".", "!", "?", ",", ";", ":"}]
        if not words:
            return torch.tensor(float("-inf"), device=self.device)
        return self.compute_inside(words, initial_scores=initial_scores)

    def score_batch(self, sentences: list[str]) -> torch.Tensor:
        """Score a batch of sentences."""
        scores = []
        for sent in sentences:
            scores.append(self.score_sentence(sent))
        return torch.stack(scores)

    def grammar_loss(self, sentences: list[str],
                      initial_scores_list: Optional[list[torch.Tensor]] = None) -> torch.Tensor:
        """
        Compute grammar loss: L_grammar = -mean(log P(sentence | grammar))
        """
        log_probs = []
        for idx, sent in enumerate(sentences):
            init_scores = initial_scores_list[idx] if initial_scores_list else None
            lp = self.score_sentence(sent, initial_scores=init_scores)
            log_probs.append(lp)

        log_probs = torch.stack(log_probs)

        PENALTY = torch.tensor(-50.0, device=self.device)
        finite_mask = log_probs > LOG_ZERO + 1
        log_probs = torch.where(finite_mask, log_probs, PENALTY)

        return -log_probs.mean()


# ============================================================
# GrammarScorer: high-level interface for training loop
# ============================================================

class GrammarScorer:
    """High-level interface for the constrained trainer."""

    def __init__(self, grammar, lexicon_path: str, device: str = "cpu"):
        with open(lexicon_path, "r") as f:
            self.lexicon = json.load(f)

        self.inside = DifferentiableInsideAlgorithm(
            grammar=grammar, lexicon_map=self.lexicon, device=device,
        )
        self.device = device

    def compute_loss(self, sentences: list[str],
                      initial_scores_list: Optional[list[torch.Tensor]] = None) -> torch.Tensor:
        return self.inside.grammar_loss(sentences, initial_scores_list)

    def score_sentences(self, sentences: list[str]) -> torch.Tensor:
        return self.inside.score_batch(sentences)

    def discriminates(self, grammatical: str, ungrammatical: str) -> bool:
        g_score = self.inside.score_sentence(grammatical)
        u_score = self.inside.score_sentence(ungrammatical)
        return g_score.item() > u_score.item()


# ============================================================
# CLI
# ============================================================

def main():
    import time
    logging.basicConfig(level=logging.INFO)

    from src.grammar.pcfg import build_toy_grammar, build_toy_lexicon

    grammar = build_toy_grammar()
    lexicon = build_toy_lexicon()

    inside = DifferentiableInsideAlgorithm(grammar, lexicon, device="cpu")

    print("=" * 60)
    print("INSIDE ALGORITHM TEST (v3 - vectorized)")
    print("=" * 60)

    grammatical = [
        "the big dog runs",
        "a cat sees the mouse",
        "the happy bird eats a small fish",
    ]
    ungrammatical = [
        "dog the runs",
        "the dog sees",
        "a the cat runs",
    ]

    print("\nGrammatical sentences:")
    for sent in grammatical:
        score = inside.score_sentence(sent)
        print(f"  {sent:40s} -> {score.item():.4f}")

    print("\nUngrammatical sentences:")
    for sent in ungrammatical:
        score = inside.score_sentence(sent)
        print(f"  {sent:40s} -> {score.item():.4f}")

    # Gradient test
    print("\nGradient flow test:")
    words = "the big dog runs".split()
    n = len(words)
    token_logits = torch.randn(n, inside.num_nts, requires_grad=True)
    init_scores = torch.log_softmax(token_logits, dim=-1)
    score = inside.compute_inside(words, initial_scores=init_scores)
    loss = -score
    loss.backward()
    print(f"  Score: {score.item():.4f}")
    print(f"  Grad exists: {token_logits.grad is not None}")
    if token_logits.grad is not None:
        print(f"  Max |grad|: {token_logits.grad.abs().max().item():.6f}")

    # Speed test
    print("\nSpeed test (1000 iterations):")
    words = "the big dog runs".split()
    n = len(words)
    start = time.time()
    for _ in range(1000):
        token_logits = torch.randn(n, inside.num_nts, requires_grad=True)
        init_scores = torch.log_softmax(token_logits, dim=-1)
        score = inside.compute_inside(words, initial_scores=init_scores)
        (-score).backward()
    elapsed = time.time() - start
    print(f"  {1000/elapsed:.0f} sentences/sec ({elapsed:.2f}s for 1000)")


if __name__ == "__main__":
    main()
