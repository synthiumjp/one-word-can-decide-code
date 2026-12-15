r"""Second-tokenizer replication of Study 2 (followup/PLAN_TOK_FROZEN.md): build the alternative tokenizer and run the
pre-training checks. Reads only the corpus, the tokenizers and exposure/items.json; no model, no outcome.

Tokenizer: WordPiece (tokenizers.models.WordPiece, WordPieceTrainer, continuation prefix "##"), vocab 8000, trained on
the full AO-CHILDES corpus (data/raw/ao-childes.txt, the corpus phase1/tokenizer was trained on), with the same
Whitespace pre-tokenizer, no normalizer, the same five special tokens at ids 0-4 and the same [CLS] $A [SEP]
post-processor as phase1/tokenizer, plus a WordPiece decoder. Only the subword algorithm differs (BPE -> WordPiece);
the vocabulary size and hence the model's size are unchanged.

Usage (Windows):  py -3.12 followup/make_tokenizer_TOK.py [--vocab 8000] [--out followup/tokenizer_TOK]
Writes <out>/tokenizer.json and <out>/checks.json.
"""
import argparse, json
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
from tokenizers import decoders
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import WordPieceTrainer

ROOT = Path(__file__).resolve().parent.parent
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def build(vocab, out):
    lines = [l.strip() for l in open(ROOT / "data/raw/ao-childes.txt", encoding="utf-8") if l.strip()]
    tok = Tokenizer(WordPiece(unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.decoder = decoders.WordPiece()
    tr = WordPieceTrainer(vocab_size=vocab, special_tokens=SPECIAL, show_progress=False)
    tok.train_from_iterator(lines, tr)
    assert [tok.token_to_id(s) for s in SPECIAL] == [0, 1, 2, 3, 4]
    tok.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
                                            special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    return lines


def checks(lines, out):
    A = Tokenizer.from_file(str(ROOT / "phase1/tokenizer/tokenizer.json"))
    B = Tokenizer.from_file(str(out / "tokenizer.json"))
    enc = lambda T, s: T.encode(s, add_special_tokens=False).tokens
    res = {"vocab_size": B.get_vocab_size()}
    res["single_token"] = {w: enc(B, w) for w in ("that", "what", "who", "it")}
    items = json.load(open(ROOT / "exposure/items.json", encoding="utf-8"))["items"]
    # segmentation differences, word level, over item sentences and a corpus sample
    def word_diff(sents):
        n = d = 0
        seen = Counter()
        for s in sents:
            for w in s.split():
                n += 1
                seen[w] += 1
        types_diff = {w for w in seen if enc(A, w) != enc(B, w)}
        tok_diff = sum(c for w, c in seen.items() if w in types_diff)
        return {"word_tokens": n, "word_types": len(seen), "types_segmented_differently": len(types_diff),
                "share_types": len(types_diff) / len(seen), "share_tokens": tok_diff / n}
    sents = [x["good"] for x in items] + [x["bad"] for x in items]
    res["items_words"] = word_diff(sents)
    res["corpus_words_every_20th_line"] = word_diff(lines[::20])
    strip = lambda ts: [t[2:] if t.startswith("##") else t for t in ts]
    res["items_sentences_tokenized_differently"] = sum(enc(A, s) != strip(enc(B, s)) for s in sents) / len(sents)
    cnt = Counter(w for l in lines for w in l.split())
    top = [w for w, _ in cnt.most_common(500)]
    res["top500_corpus_words_split"] = {"bpe": sum(len(enc(A, w)) > 1 for w in top), "wordpiece": sum(len(enc(B, w)) > 1 for w in top)}
    res["mean_tokens_per_item_sentence"] = {"bpe": sum(len(enc(A, s)) for s in sents) / len(sents),
                                            "wordpiece": sum(len(enc(B, s)) for s in sents) / len(sents)}
    # paradigm classes under the new tokenizer
    import csv
    pidx = {r["paradigm"]: r for r in csv.DictReader(open(ROOT / "results/exposure/paradigm_index.csv", encoding="utf-8"))}
    key = lambda x: f"{x['bench']}/{x['paradigm']}"
    oo = [p for p, r in pidx.items() if r["class"] == "order-only"]
    bad_oo = Counter()
    for x in items:
        if key(x) in oo and Counter(enc(B, x["good"])) != Counter(enc(B, x["bad"])):
            bad_oo[key(x)] += 1
    res["order_only_paradigms"] = len(oo)
    res["order_only_pairs_not_token_identical_wordpiece"] = dict(bad_oo)
    that_par = [p for p, r in pidx.items() if r["class"] == "critical-token" and r["critical_word"] == "that"]
    share = {}
    for p in that_par:
        xs = [x for x in items if key(x) == p]
        def has_that(T):
            k = 0
            for x in xs:
                g, b = enc(T, x["good"]), enc(T, x["bad"])
                ex = (Counter(g) - Counter(b)) + (Counter(b) - Counter(g))
                k += ex["that"] > 0
            return k / len(xs)
        share[p] = {"bpe": has_that(A), "wordpiece": has_that(B), "n": len(xs)}
    res["that_critical_share"] = share
    (out / "checks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=8000)
    ap.add_argument("--out", default="followup/tokenizer_TOK")
    a = ap.parse_args()
    out = ROOT / a.out
    checks(build(a.vocab, out), out)
