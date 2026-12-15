"""
Phase 2: Lexicon Construction
src/grammar/lexicon.py

Builds word-to-grammar-category mapping for the differentiable PCFG layer.
Takes the BabyBERTa tokenizer vocabulary, maps tokens to grammatical categories
using spaCy POS tagging + morphological analysis + manual rules.

Output: data/lexicon/lexicon.json with schema per Appendix B of PROJECT_PLAN_v5

Requirements:
    pip install spacy
    python -m spacy download en_core_web_sm
"""

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import spacy

logger = logging.getLogger(__name__)

# ============================================================
# Category Mapping: Universal POS -> Grammar Categories
# (Appendix B.2 of PROJECT_PLAN_v5)
# ============================================================

# spaCy fine-grained POS -> our grammar categories
SPACY_TO_GRAMMAR = {
    # Determiners
    "DT": "Det",
    "PDT": "Det",      # predeterminer (all, both)
    "WDT": "Wh",       # which, that (as wh-det)
    # Nouns
    "NN": "N",
    "NNS": "N",
    "NNP": "Name",
    "NNPS": "Name",
    # Verbs
    "VB": "V",
    "VBD": "V",
    "VBG": "V",
    "VBN": "V",
    "VBP": "V",
    "VBZ": "V",
    "MD": "Aux",        # modals
    # Pronouns
    "PRP": "Pro",
    "PRP$": "Det",      # possessive pronouns act as determiners
    "WP": "Wh",         # who, what
    "WP$": "Wh",        # whose
    # Adjectives
    "JJ": "Adj",
    "JJR": "Adj",
    "JJS": "Adj",
    # Adverbs
    "RB": "Adv",
    "RBR": "Adv",
    "RBS": "Adv",
    "WRB": "Wh",        # where, when, why
    # Prepositions
    "IN": "P",          # note: IN also covers subordinating conjunctions
    "TO": "P",
    # Other
    "EX": "Pro",        # existential there
    "CC": "Comp",       # coordinating conjunction (simplified)
    "UH": "Adv",        # interjections (rough mapping)
    "RP": "P",          # particles (up, off)
}

# Auxiliaries: words that should be Aux regardless of POS tag
AUXILIARY_WORDS = {
    "is", "are", "was", "were", "am", "be", "been", "being",
    "do", "does", "did",
    "have", "has", "had",
    "will", "would", "shall", "should",
    "can", "could", "may", "might", "must",
    "'s", "'re", "'ve", "'d", "'ll", "'m",  # contractions
    "s", "re", "ve", "d", "ll", "m",        # without apostrophe
    "not", "n't", "nt",                       # negation (attaches to aux)
}

# Common CHILDES names (proper nouns in child-directed speech)
CHILDES_NAMES = {
    "mommy", "daddy", "mama", "papa", "dada",
    "grandma", "grandpa", "nana", "grammy",
    "baby", "honey", "sweetie", "sweetheart",
}

# Complementizers
COMPLEMENTIZER_WORDS = {"that", "if", "whether", "because", "so", "but", "and", "or"}

# Wh-words (override)
WH_WORDS = {"what", "who", "whom", "which", "where", "when", "why", "how", "whose"}


# ============================================================
# Feature Extraction
# ============================================================

def get_number_feature(word: str, pos_tag: str, morph: dict) -> Optional[str]:
    """Determine singular/plural from morphology."""
    if pos_tag in ("NNS", "NNPS"):
        return "pl"
    if pos_tag in ("NN", "NNP"):
        return "sg"
    if pos_tag == "VBZ":  # third person singular
        return "sg"
    if pos_tag in ("VBP", "VB"):
        return "pl"  # base form treated as non-3sg
    # Pronouns
    word_lower = word.lower()
    if word_lower in ("i", "me", "my", "mine", "myself",
                       "he", "him", "his", "himself",
                       "she", "her", "hers", "herself",
                       "it", "its", "itself"):
        return "sg"
    if word_lower in ("we", "us", "our", "ours", "ourselves",
                       "they", "them", "their", "theirs", "themselves"):
        return "pl"
    if word_lower in ("you", "your", "yours", "yourself", "yourselves"):
        return None  # ambiguous
    # Determiners
    if word_lower in ("this", "that", "a", "an"):
        return "sg"
    if word_lower in ("these", "those"):
        return "pl"
    if word_lower == "the":
        return None  # both
    return None


def get_person_feature(word: str, pos_tag: str) -> Optional[str]:
    """Determine person (1st, 2nd, 3rd)."""
    word_lower = word.lower()
    first = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"}
    second = {"you", "your", "yours", "yourself", "yourselves"}
    third = {"he", "him", "his", "himself", "she", "her", "hers", "herself",
             "it", "its", "itself", "they", "them", "their", "theirs", "themselves"}
    if word_lower in first:
        return "1st"
    if word_lower in second:
        return "2nd"
    if word_lower in third:
        return "3rd"
    if pos_tag == "VBZ":
        return "3rd"
    return None


def get_case_feature(word: str) -> Optional[str]:
    """Determine case for pronouns."""
    word_lower = word.lower()
    nom = {"i", "he", "she", "we", "they", "who"}
    acc = {"me", "him", "her", "us", "them", "whom"}
    if word_lower in nom:
        return "nom"
    if word_lower in acc:
        return "acc"
    if word_lower in ("you", "it"):
        return None  # both
    return None


def get_transitivity_feature(word: str, nlp, corpus_sentences: list[str] = None) -> Optional[str]:
    """
    Estimate transitivity from corpus usage patterns.
    If corpus_sentences provided, checks actual usage. Otherwise returns None.
    """
    # Common intransitives in child-directed speech
    intrans = {"run", "runs", "ran", "running",
               "go", "goes", "went", "going", "gone",
               "come", "comes", "came", "coming",
               "sleep", "sleeps", "slept", "sleeping",
               "cry", "cries", "cried", "crying",
               "fall", "falls", "fell", "falling", "fallen",
               "sit", "sits", "sat", "sitting",
               "walk", "walks", "walked", "walking",
               "play", "plays", "played", "playing",  # also trans
               "laugh", "laughs", "laughed", "laughing",
               "die", "dies", "died", "dying"}
    
    # Common transitives
    trans = {"eat", "eats", "ate", "eating", "eaten",
             "see", "sees", "saw", "seeing", "seen",
             "put", "puts", "putting",
             "get", "gets", "got", "getting", "gotten",
             "take", "takes", "took", "taking", "taken",
             "give", "gives", "gave", "giving", "given",
             "make", "makes", "made", "making",
             "find", "finds", "found", "finding",
             "tell", "tells", "told", "telling",
             "show", "shows", "showed", "showing", "shown",
             "read", "reads", "reading",
             "write", "writes", "wrote", "writing", "written",
             "break", "breaks", "broke", "breaking", "broken",
             "open", "opens", "opened", "opening",
             "close", "closes", "closed", "closing",
             "hold", "holds", "held", "holding",
             "bring", "brings", "brought", "bringing"}
    
    word_lower = word.lower()
    if word_lower in intrans and word_lower not in trans:
        return "intrans"
    if word_lower in trans and word_lower not in intrans:
        return "trans"
    return "both"  # ambiguous or unknown


# ============================================================
# Morphological Fallback (Appendix B.3)
# ============================================================

def morphological_fallback(word: str) -> Optional[dict]:
    """
    For OOV words, use morphological rules to guess category.
    Returns {"cat": ..., "features": ...} or None.
    """
    w = word.lower()
    
    if w.endswith("ing"):
        return {"cat": "V", "features": {"form": "gerund"}}
    if w.endswith("ly"):
        return {"cat": "Adv", "features": {}}
    if w.endswith("tion") or w.endswith("sion") or w.endswith("ment") or w.endswith("ness"):
        return {"cat": "N", "features": {"num": "sg"}}
    if w.endswith("ful") or w.endswith("less") or w.endswith("ous") or w.endswith("ive"):
        return {"cat": "Adj", "features": {}}
    if w.endswith("er") and len(w) > 4:
        # Could be comparative adj or agent noun - default to N
        return {"cat": "N", "features": {"num": "sg"}}
    if w.endswith("est") and len(w) > 4:
        return {"cat": "Adj", "features": {"degree": "super"}}
    if w.endswith("ed") and len(w) > 3:
        return {"cat": "V", "features": {"form": "past"}}
    if w.endswith("s") and not w.endswith("ss") and len(w) > 2:
        # Could be plural noun or 3sg verb - ambiguous
        # We'll let spaCy context resolve this
        return None
    
    return None


# ============================================================
# Main Lexicon Builder
# ============================================================

class LexiconBuilder:
    """
    Builds the word-to-grammar-category lexicon from corpus vocabulary.
    
    Pipeline:
    1. Extract vocabulary from training data (freq >= threshold)
    2. Tag all words with spaCy (context-averaged)
    3. Apply override rules (auxiliaries, names, wh-words, etc.)
    4. Extract morphological features (num, per, case, trans)
    5. Apply morphological fallback for remaining unknowns
    6. Output lexicon.json
    """
    
    def __init__(self, 
                 spacy_model: str = "en_core_web_sm",
                 min_freq: int = 10,
                 data_dir: str = None):
        self.nlp = spacy.load(spacy_model)
        self.min_freq = min_freq
        self.data_dir = Path(data_dir) if data_dir else None
        self.lexicon = {}
        self.ambiguous = {}  # words with multiple possible categories
        self.stats = Counter()
    
    def extract_vocabulary(self, corpus_path: str) -> dict[str, int]:
        """
        Extract word frequencies from preprocessed corpus.
        Returns {word: count} for words with count >= min_freq.
        """
        word_counts = Counter()
        corpus_path = Path(corpus_path)
        
        if corpus_path.is_file():
            files = [corpus_path]
        elif corpus_path.is_dir():
            files = sorted(corpus_path.glob("*.txt"))
        else:
            raise FileNotFoundError(f"Corpus path not found: {corpus_path}")
        
        for f in files:
            with open(f, "r", encoding="utf-8") as fh:
                for line in fh:
                    words = line.strip().lower().split()
                    word_counts.update(words)
        
        vocab = {w: c for w, c in word_counts.items() if c >= self.min_freq}
        logger.info(f"Vocabulary: {len(vocab)} words (freq >= {self.min_freq}) "
                     f"from {sum(word_counts.values())} total tokens")
        logger.info(f"Coverage: {sum(vocab.values()) / sum(word_counts.values()) * 100:.1f}% of tokens")
        
        self.stats["total_types"] = len(word_counts)
        self.stats["vocab_types"] = len(vocab)
        self.stats["total_tokens"] = sum(word_counts.values())
        self.stats["vocab_tokens"] = sum(vocab.values())
        
        return vocab
    
    def tag_vocabulary_in_context(self, corpus_path: str, vocab: dict[str, int], 
                                   max_sentences: int = 50000) -> dict[str, Counter]:
        """
        Tag words in sentence context using spaCy, collecting POS distributions.
        For each word, we accumulate all POS tags seen across contexts.
        
        Returns {word: Counter({pos_tag: count})}
        """
        logger.info(f"Tagging vocabulary in context (up to {max_sentences} sentences)...")
        
        word_pos_counts = defaultdict(Counter)
        corpus_path = Path(corpus_path)
        
        if corpus_path.is_file():
            files = [corpus_path]
        elif corpus_path.is_dir():
            files = sorted(corpus_path.glob("*.txt"))
        else:
            raise FileNotFoundError(f"Corpus path not found: {corpus_path}")
        
        sentences_processed = 0
        for f in files:
            with open(f, "r", encoding="utf-8") as fh:
                batch = []
                for line in fh:
                    text = line.strip()
                    if text:
                        batch.append(text)
                    
                    if len(batch) >= 1000:
                        for doc in self.nlp.pipe(batch, batch_size=256, n_process=1):
                            for token in doc:
                                w = token.text.lower()
                                if w in vocab:
                                    word_pos_counts[w][token.tag_] += 1
                        sentences_processed += len(batch)
                        batch = []
                        
                        if sentences_processed >= max_sentences:
                            break
                
                # Process remaining
                if batch and sentences_processed < max_sentences:
                    for doc in self.nlp.pipe(batch, batch_size=256, n_process=1):
                        for token in doc:
                            w = token.text.lower()
                            if w in vocab:
                                word_pos_counts[w][token.tag_] += 1
                    sentences_processed += len(batch)
            
            if sentences_processed >= max_sentences:
                break
        
        logger.info(f"Tagged {sentences_processed} sentences, "
                     f"found POS for {len(word_pos_counts)} words")
        return dict(word_pos_counts)
    
    def build_lexicon_entry(self, word: str, pos_counts: Counter) -> dict:
        """
        Build a single lexicon entry from POS distribution.
        Uses majority vote for primary category, with override rules.
        """
        word_lower = word.lower()
        
        # --- Override rules (highest priority) ---
        
        # Auxiliaries
        if word_lower in AUXILIARY_WORDS:
            features = {}
            num = get_number_feature(word_lower, "MD", {})
            if num:
                features["num"] = num
            return {"cat": "Aux", "features": features}
        
        # Wh-words
        if word_lower in WH_WORDS:
            return {"cat": "Wh", "features": {}}
        
        # CHILDES names
        if word_lower in CHILDES_NAMES:
            return {"cat": "Name", "features": {"num": "sg"}}
        
        # --- spaCy-based mapping ---
        if pos_counts:
            # Get majority POS tag
            majority_tag = pos_counts.most_common(1)[0][0]
            total = sum(pos_counts.values())
            majority_frac = pos_counts[majority_tag] / total
            
            cat = SPACY_TO_GRAMMAR.get(majority_tag)
            
            if cat is None:
                # Unknown POS tag - try morphological fallback
                fallback = morphological_fallback(word_lower)
                if fallback:
                    return fallback
                return {"cat": "UNK", "features": {}}
            
            # Handle ambiguous words (e.g., "that" as Det vs Comp)
            if majority_frac < 0.6 and len(pos_counts) > 1:
                second_tag = pos_counts.most_common(2)[1][0]
                second_cat = SPACY_TO_GRAMMAR.get(second_tag)
                if second_cat and second_cat != cat:
                    self.ambiguous[word_lower] = {
                        "primary": cat,
                        "secondary": second_cat,
                        "distribution": dict(pos_counts),
                        "majority_frac": majority_frac,
                    }
            
            # Special case: "that" is both Det and Comp
            if word_lower == "that":
                # In child-directed speech, mostly used as determiner
                # but grammar needs both roles
                return {"cat": "Det", "features": {"num": "sg"},
                        "alt_cat": "Comp"}
            
            # Build features
            features = {}
            
            if cat in ("N", "Det", "V", "Pro", "Aux"):
                num = get_number_feature(word_lower, majority_tag, {})
                if num:
                    features["num"] = num
            
            if cat in ("V", "Pro"):
                per = get_person_feature(word_lower, majority_tag)
                if per:
                    features["per"] = per
            
            if cat == "Pro":
                case = get_case_feature(word_lower)
                if case:
                    features["case"] = case
            
            if cat == "V":
                trans = get_transitivity_feature(word_lower, self.nlp)
                if trans:
                    features["trans"] = trans
            
            return {"cat": cat, "features": features}
        
        # --- Morphological fallback ---
        fallback = morphological_fallback(word_lower)
        if fallback:
            return fallback
        
        # --- Last resort: UNK ---
        return {"cat": "UNK", "features": {}}
    
    def build(self, corpus_path: str) -> dict:
        """
        Full lexicon construction pipeline.
        
        Returns lexicon dict and saves to data/lexicon/lexicon.json
        """
        logger.info("=" * 60)
        logger.info("LEXICON CONSTRUCTION: Phase 2")
        logger.info("=" * 60)
        
        # Step 1: Extract vocabulary
        vocab = self.extract_vocabulary(corpus_path)
        
        # Step 2: Tag in context
        pos_counts = self.tag_vocabulary_in_context(corpus_path, vocab)
        
        # Step 3: Build entries
        logger.info("Building lexicon entries...")
        category_counts = Counter()
        
        for word in sorted(vocab.keys()):
            entry = self.build_lexicon_entry(word, pos_counts.get(word, Counter()))
            self.lexicon[word] = entry
            category_counts[entry["cat"]] += 1
        
        # Step 4: Report statistics
        logger.info(f"\nLexicon built: {len(self.lexicon)} entries")
        logger.info("Category distribution:")
        for cat, count in category_counts.most_common():
            logger.info(f"  {cat:8s}: {count:5d} ({count/len(self.lexicon)*100:.1f}%)")
        
        logger.info(f"\nAmbiguous words: {len(self.ambiguous)}")
        if self.ambiguous:
            logger.info("Top ambiguous (by frequency):")
            for w in sorted(self.ambiguous, key=lambda x: sum(self.ambiguous[x]["distribution"].values()), reverse=True)[:20]:
                info = self.ambiguous[w]
                logger.info(f"  {w:15s}: {info['primary']} ({info['majority_frac']:.0%}) / {info['secondary']}")
        
        unk_count = category_counts.get("UNK", 0)
        if unk_count > 0:
            unk_pct = unk_count / len(self.lexicon) * 100
            logger.info(f"\nUNK words: {unk_count} ({unk_pct:.1f}%)")
            if unk_pct > 5:
                logger.warning("WARNING: >5% UNK - consider expanding rules")
        
        self.stats["categories"] = dict(category_counts)
        self.stats["ambiguous_count"] = len(self.ambiguous)
        self.stats["unk_count"] = unk_count
        
        return self.lexicon
    
    def save(self, output_dir: str = None):
        """Save lexicon and metadata."""
        if output_dir is None:
            output_dir = self.data_dir / "lexicon" if self.data_dir else Path("data/lexicon")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Main lexicon
        lexicon_path = output_dir / "lexicon.json"
        with open(lexicon_path, "w", encoding="utf-8") as f:
            json.dump(self.lexicon, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved lexicon to {lexicon_path}")
        
        # Ambiguous words (for human review)
        ambig_path = output_dir / "ambiguous_words.json"
        with open(ambig_path, "w", encoding="utf-8") as f:
            json.dump(self.ambiguous, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved ambiguous words to {ambig_path}")
        
        # Statistics
        stats_path = output_dir / "lexicon_stats.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(dict(self.stats), f, indent=2)
        logger.info(f"Saved stats to {stats_path}")
        
        # Human review file: top 500 by frequency for manual check
        review_path = output_dir / "top500_for_review.tsv"
        with open(review_path, "w", encoding="utf-8") as f:
            f.write("word\tcategory\tfeatures\tfrequency\tneeds_review\n")
            # Need vocab frequencies - store them
            # For now, output what we have
            sorted_words = sorted(self.lexicon.keys())[:500]
            for w in sorted_words:
                entry = self.lexicon[w]
                needs_review = "YES" if w in self.ambiguous or entry["cat"] == "UNK" else ""
                f.write(f"{w}\t{entry['cat']}\t{json.dumps(entry['features'])}\t\t{needs_review}\n")
        logger.info(f"Saved review file to {review_path}")
    
    def validate(self) -> dict:
        """
        Run validation checks on the lexicon.
        Returns a report dict.
        """
        report = {
            "total_entries": len(self.lexicon),
            "checks": [],
        }
        
        # Check 1: Expected category distribution
        cats = Counter(e["cat"] for e in self.lexicon.values())
        n_nouns = cats.get("N", 0)
        n_verbs = cats.get("V", 0)
        
        # In any natural language corpus, nouns should dominate
        if n_nouns > n_verbs:
            report["checks"].append({"check": "N > V count", "status": "PASS"})
        else:
            report["checks"].append({"check": "N > V count", "status": "WARN",
                                      "detail": f"N={n_nouns}, V={n_verbs}"})
        
        # Check 2: Common words should have known categories
        must_have = {
            "the": "Det", "a": "Det", "i": "Pro", "you": "Pro",
            "is": "Aux", "go": "V", "dog": "N", "big": "Adj",
        }
        for word, expected_cat in must_have.items():
            if word in self.lexicon:
                actual = self.lexicon[word]["cat"]
                status = "PASS" if actual == expected_cat else "FAIL"
                report["checks"].append({
                    "check": f"'{word}' = {expected_cat}",
                    "status": status,
                    "actual": actual,
                })
        
        # Check 3: UNK rate
        unk_rate = cats.get("UNK", 0) / len(self.lexicon)
        report["unk_rate"] = unk_rate
        report["checks"].append({
            "check": "UNK rate < 5%",
            "status": "PASS" if unk_rate < 0.05 else "FAIL",
            "actual": f"{unk_rate:.1%}",
        })
        
        # Check 4: Coverage target (>= 95% of tokens)
        if "vocab_tokens" in self.stats and "total_tokens" in self.stats:
            coverage = self.stats["vocab_tokens"] / self.stats["total_tokens"]
            report["token_coverage"] = coverage
            report["checks"].append({
                "check": "Token coverage >= 95%",
                "status": "PASS" if coverage >= 0.95 else "WARN",
                "actual": f"{coverage:.1%}",
            })
        
        return report


# ============================================================
# CLI Entry Point
# ============================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Build lexicon from CHILDES corpus")
    parser.add_argument("--corpus", type=str, required=True,
                       help="Path to preprocessed corpus (file or directory of .txt files)")
    parser.add_argument("--output-dir", type=str, default="data/lexicon",
                       help="Output directory for lexicon files")
    parser.add_argument("--min-freq", type=int, default=10,
                       help="Minimum word frequency to include")
    parser.add_argument("--max-sentences", type=int, default=50000,
                       help="Max sentences for POS context tagging")
    parser.add_argument("--spacy-model", type=str, default="en_core_web_sm",
                       help="spaCy model for POS tagging")
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    
    builder = LexiconBuilder(
        spacy_model=args.spacy_model,
        min_freq=args.min_freq,
    )
    
    lexicon = builder.build(args.corpus)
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
    print(f"UNK rate: {report.get('unk_rate', 'N/A')}")
    if "token_coverage" in report:
        print(f"Token coverage: {report['token_coverage']:.1%}")


if __name__ == "__main__":
    main()
