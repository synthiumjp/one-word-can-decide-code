"""
Phase 3: Probabilistic Context-Free Grammar (PCFG) Definition
src/grammar/pcfg.py

Defines the grammar rules from Appendix A of PROJECT_PLAN_v5.
Phase 1 rules: Phrase structure (no agreement features).
Phase 2 rules: Agreement features via feature unification.

The grammar is represented as weighted production rules that can be
used by the inside-outside algorithm for differentiable scoring.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)


# ============================================================
# Data Structures
# ============================================================

@dataclass
class Rule:
    """A single PCFG production rule."""
    lhs: str                    # Left-hand side nonterminal (e.g., "S")
    rhs: tuple[str, ...]        # Right-hand side symbols (e.g., ("NP", "VP"))
    log_prob: float = 0.0       # Log probability of this rule
    features: dict = field(default_factory=dict)  # Feature constraints
    phase: int = 1              # Which phase introduced this rule

    @property
    def is_terminal(self) -> bool:
        """True if this is a preterminal rule (RHS is a single terminal category)."""
        return len(self.rhs) == 1 and self.rhs[0][0].islower()

    @property
    def is_unary(self) -> bool:
        return len(self.rhs) == 1

    @property
    def is_binary(self) -> bool:
        return len(self.rhs) == 2

    @property
    def arity(self) -> int:
        return len(self.rhs)

    def __repr__(self):
        rhs_str = " ".join(self.rhs)
        prob_str = f" [{torch.exp(torch.tensor(self.log_prob)).item():.3f}]"
        return f"{self.lhs} -> {rhs_str}{prob_str}"


# ============================================================
# PCFG Class
# ============================================================

class PCFG:
    """
    Probabilistic Context-Free Grammar.
    
    Stores rules in Chomsky Normal Form (CNF) for efficient parsing.
    Non-CNF rules are binarized during construction.
    
    The grammar supports two phases:
    - Phase 1: Pure phrase structure rules
    - Phase 2: Feature-augmented rules (agreement)
    """

    def __init__(self):
        self.rules: list[Rule] = []
        self.nonterminals: set[str] = set()
        self.terminals: set[str] = set()  # Grammar categories (Det, N, V, etc.)
        self.start_symbol: str = "S"

        # Indexed rule lookups (built by _index_rules)
        self._binary_rules: dict[tuple[str, str], list[tuple[str, float]]] = {}
        self._unary_rules: dict[str, list[tuple[str, float]]] = {}
        self._rules_by_lhs: dict[str, list[Rule]] = {}

        # For CNF binarization
        self._binarized: bool = False

    def add_rule(self, lhs: str, rhs: list[str], prob: float = 1.0,
                 features: dict = None, phase: int = 1):
        """Add a production rule."""
        import math
        rule = Rule(
            lhs=lhs,
            rhs=tuple(rhs),
            log_prob=math.log(max(prob, 1e-30)),
            features=features or {},
            phase=phase,
        )
        self.rules.append(rule)
        self.nonterminals.add(lhs)
        for sym in rhs:
            if sym[0].isupper() or sym.startswith("_"):
                self.nonterminals.add(sym)

    def build_phase1_grammar(self):
        """
        Build Phase 1 phrase structure grammar from Appendix A.1.
        
        S -> NP VP [1.0]
        NP -> Det N [0.4]
        NP -> Det Adj N [0.2]
        NP -> Pro [0.2]
        NP -> Name [0.1]
        NP -> NP PP [0.1]
        VP -> V [0.2]
        VP -> V NP [0.4]
        VP -> V NP NP [0.1]
        VP -> V CP [0.1]
        VP -> Aux VP [0.2]
        PP -> P NP [1.0]
        CP -> Comp S [0.5]
        CP -> Wh S [0.5]
        """
        self.start_symbol = "S"

        # S rules
        self.add_rule("S", ["NP", "VP"], prob=1.0, phase=1)

        # NP rules
        self.add_rule("NP", ["Det", "N"], prob=0.4, phase=1)
        self.add_rule("NP", ["Det", "Adj", "N"], prob=0.2, phase=1)
        self.add_rule("NP", ["Pro"], prob=0.2, phase=1)
        self.add_rule("NP", ["Name"], prob=0.1, phase=1)
        self.add_rule("NP", ["NP", "PP"], prob=0.1, phase=1)

        # VP rules
        self.add_rule("VP", ["V"], prob=0.2, phase=1)
        self.add_rule("VP", ["V", "NP"], prob=0.4, phase=1)
        self.add_rule("VP", ["V", "NP", "NP"], prob=0.1, phase=1)
        self.add_rule("VP", ["V", "CP"], prob=0.1, phase=1)
        self.add_rule("VP", ["Aux", "VP"], prob=0.2, phase=1)

        # PP rules
        self.add_rule("PP", ["P", "NP"], prob=1.0, phase=1)

        # CP rules
        self.add_rule("CP", ["Comp", "S"], prob=0.5, phase=1)
        self.add_rule("CP", ["Wh", "S"], prob=0.5, phase=1)

        # Define terminal categories
        self.terminals = {"Det", "N", "V", "Pro", "Name", "Adj", "Adv", "Aux",
                          "P", "Comp", "Wh", "UNK"}

        self._binarize()
        self._index_rules()

        logger.info(f"Phase 1 grammar: {len(self.rules)} rules "
                     f"({len(self.nonterminals)} nonterminals, "
                     f"{len(self.terminals)} terminal categories)")

    def _binarize(self):
        """
        Convert grammar to Chomsky Normal Form (CNF).
        
        Rules with RHS > 2 symbols are split into binary rules
        using intermediate nonterminals.
        
        e.g., NP -> Det Adj N becomes:
              NP -> Det _NP_Det_Adj_N
              _NP_Det_Adj_N -> Adj N
              
        e.g., VP -> V NP NP becomes:
              VP -> V _VP_V_NP_NP
              _VP_V_NP_NP -> NP NP
        """
        new_rules = []
        for rule in self.rules:
            if len(rule.rhs) <= 2:
                new_rules.append(rule)
            elif len(rule.rhs) == 3:
                # Create intermediate nonterminal
                intermediate = f"_{rule.lhs}_{'_'.join(rule.rhs)}"
                self.nonterminals.add(intermediate)

                # First rule: LHS -> first_symbol intermediate
                import math
                new_rules.append(Rule(
                    lhs=rule.lhs,
                    rhs=(rule.rhs[0], intermediate),
                    log_prob=rule.log_prob,
                    features=rule.features,
                    phase=rule.phase,
                ))

                # Second rule: intermediate -> remaining symbols (prob 1.0)
                new_rules.append(Rule(
                    lhs=intermediate,
                    rhs=(rule.rhs[1], rule.rhs[2]),
                    log_prob=0.0,  # log(1.0) = 0
                    features={},
                    phase=rule.phase,
                ))
            else:
                raise ValueError(f"Rules with arity > 3 not supported: {rule}")

        self.rules = new_rules
        self._binarized = True

    def _index_rules(self):
        """Build lookup indices for efficient parsing."""
        self._binary_rules = {}
        self._unary_rules = {}
        self._rules_by_lhs = {}

        for rule in self.rules:
            # Index by LHS
            if rule.lhs not in self._rules_by_lhs:
                self._rules_by_lhs[rule.lhs] = []
            self._rules_by_lhs[rule.lhs].append(rule)

            if rule.is_binary:
                key = (rule.rhs[0], rule.rhs[1])
                if key not in self._binary_rules:
                    self._binary_rules[key] = []
                self._binary_rules[key].append((rule.lhs, rule.log_prob))

            elif rule.is_unary:
                key = rule.rhs[0]
                if key not in self._unary_rules:
                    self._unary_rules[key] = []
                self._unary_rules[key].append((rule.lhs, rule.log_prob))

    def get_binary_rules(self, B: str, C: str) -> list[tuple[str, float]]:
        """Get all rules A -> B C with their log probabilities."""
        return self._binary_rules.get((B, C), [])

    def get_unary_rules(self, B: str) -> list[tuple[str, float]]:
        """Get all rules A -> B with their log probabilities."""
        return self._unary_rules.get(B, [])

    def get_rules_for(self, lhs: str) -> list[Rule]:
        """Get all rules with given LHS."""
        return self._rules_by_lhs.get(lhs, [])

    def get_nonterminal_index(self) -> dict[str, int]:
        """Map nonterminals to integer indices for tensor operations."""
        return {nt: i for i, nt in enumerate(sorted(self.nonterminals))}

    def get_terminal_index(self) -> dict[str, int]:
        """Map terminal categories to integer indices."""
        return {t: i for i, t in enumerate(sorted(self.terminals))}

    def summary(self) -> str:
        """Print grammar summary."""
        lines = [
            f"PCFG Summary:",
            f"  Start symbol: {self.start_symbol}",
            f"  Nonterminals: {len(self.nonterminals)}",
            f"  Terminal categories: {len(self.terminals)}",
            f"  Rules: {len(self.rules)}",
            f"  Binary rules: {sum(1 for r in self.rules if r.is_binary)}",
            f"  Unary rules: {sum(1 for r in self.rules if r.is_unary)}",
            "",
            "  Rules:",
        ]
        for rule in self.rules:
            lines.append(f"    {rule}")
        return "\n".join(lines)


# ============================================================
# Toy Grammar for Go/No-Go Testing (Appendix C.1)
# ============================================================

def build_toy_grammar() -> PCFG:
    """
    Build the toy grammar from Appendix C.1 for go/no-go testing.
    
    Vocabulary: 50 words (10 each: Det, N, V_intrans, V_trans, Adj)
    Rules:
        S -> NP VP [1.0]
        NP -> Det N [0.6]
        NP -> Det Adj N [0.4]
        VP -> V_intrans [0.3]
        VP -> V_trans NP [0.7]
    """
    grammar = PCFG()
    grammar.start_symbol = "S"

    grammar.add_rule("S", ["NP", "VP"], prob=1.0)
    grammar.add_rule("NP", ["Det", "N"], prob=0.6)
    grammar.add_rule("NP", ["Det", "Adj", "N"], prob=0.4)
    grammar.add_rule("VP", ["V_intrans"], prob=0.3)
    grammar.add_rule("VP", ["V_trans", "NP"], prob=0.7)

    grammar.terminals = {"Det", "N", "V_intrans", "V_trans", "Adj"}

    grammar._binarize()
    grammar._index_rules()

    return grammar


def build_toy_lexicon() -> dict[str, str]:
    """
    Build toy lexicon for go/no-go testing.
    10 words per category = 50 words total.
    """
    lexicon = {}

    dets = ["the", "a", "this", "that", "my", "your", "his", "her", "our", "some"]
    nouns = ["dog", "cat", "bird", "mouse", "fish", "ball", "book", "car", "tree", "house"]
    v_intrans = ["runs", "sleeps", "falls", "jumps", "walks",
                 "cries", "laughs", "sits", "flies", "swims"]
    v_trans = ["sees", "eats", "likes", "finds", "reads",
               "hits", "chases", "wants", "takes", "drops"]
    adjs = ["big", "small", "red", "happy", "old",
            "new", "fast", "slow", "good", "bad"]

    for w in dets:
        lexicon[w] = "Det"
    for w in nouns:
        lexicon[w] = "N"
    for w in v_intrans:
        lexicon[w] = "V_intrans"
    for w in v_trans:
        lexicon[w] = "V_trans"
    for w in adjs:
        lexicon[w] = "Adj"

    return lexicon


# ============================================================
# CLI
# ============================================================

def main():
    """Print grammar summary."""
    logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("PHASE 1 GRAMMAR")
    print("=" * 60)
    g = PCFG()
    g.build_phase1_grammar()
    print(g.summary())

    print()
    print("=" * 60)
    print("TOY GRAMMAR (Go/No-Go)")
    print("=" * 60)
    g = build_toy_grammar()
    print(g.summary())


if __name__ == "__main__":
    main()
