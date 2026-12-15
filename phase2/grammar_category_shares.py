"""
Expected share of each terminal category among the strings the grammar
generates, under legacy and correct unary scoring. Used in the registration
to state that the predicted directions of H1-H4 are the same in both modes.

For each length n (2..12) the positional marginals P(category at position i |
length n) are computed from the inside algorithm with every rule-bearing
terminal allowed at every position; they are averaged over positions and then
over lengths, weighted by the distribution of sentence lengths (in tokens,
capped at 12) in the first 60,000 lines of the corpus.

Usage (repo root):  python phase2/grammar_category_shares.py --corpus PATH/TO/ao-childes.txt
"""
import argparse, collections, math, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.grammar.pcfg import PCFG
from src.grammar.inside_outside import DifferentiableInsideAlgorithm

TERM = ["Det", "N", "V", "Pro", "Name", "Adj", "Aux", "P", "Comp", "Wh"]
LOW = -1e9


def marginals(algo, nt, n):
    base = torch.full((n, len(nt)), LOW)
    for t in TERM:
        base[:, nt[t]] = 0.0
    total = algo.compute_inside(["x"] * n, initial_scores=base).item()
    T = np.zeros((n, len(TERM)))
    for i in range(n):
        for k, c in enumerate(TERM):
            s = base.clone(); s[i, :] = LOW; s[i, nt[c]] = 0.0
            T[i, k] = math.exp(algo.compute_inside(["x"] * n, initial_scores=s).item() - total)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tokenizer", default=str(ROOT / "phase1" / "tokenizer" / "tokenizer.json"))
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tokenizer)
    lines = [l.strip() for l in open(a.corpus, encoding="utf-8")][:60000]
    lens = collections.Counter(min(len(e.ids) - 2, 12) for e in tk.encode_batch(lines))
    tot = sum(v for k, v in lens.items() if k >= 2)
    g = PCFG(); g.build_phase1_grammar(); nt = g.get_nonterminal_index()
    for mode in ("legacy", "correct"):
        algo = DifferentiableInsideAlgorithm(g, {}, unary_mode=mode)
        share = sum(lens[n] / tot * marginals(algo, nt, n).mean(0) for n in range(2, 13))
        print(mode, {c: round(float(x), 3) for c, x in zip(TERM, share)})


if __name__ == "__main__":
    main()
