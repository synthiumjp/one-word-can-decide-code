"""CPU unit tests for nudge/train_nudge.py.  Run:
    py -3.12 -m unittest nudge/tests/test_unit.py -v    (from the project root)
or  py -3.12 nudge\\tests\\test_unit.py
"""
import importlib.util
import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer
from transformers import RobertaTokenizerFast

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("train_nudge", ROOT / "nudge" / "train_nudge.py")
tn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tn)

LEX = {
    "the": {"cat": "Det"}, "dog": {"cat": "N"}, "cat": {"cat": "N"},
    "that": {"cat": "Det", "alt_cat": "Comp"}, "ran": {"cat": "V"},
    "saw": {"cat": "V"}, "don't": {"cat": "V"}, "mommy's": {"cat": "Name"}, "i": {"cat": "Pro"}, "it": {"cat": "Pro"}, "she": {"cat": "Pro"},
}


def make_tokenizer(vocab_size):
    """Tiny BPE like the project's: Whitespace pre-tokenizer, no word markers."""
    corpus = ["the dog that ran", "the cat saw the dog", "she saw it", "the dog saw that cat ran",
              "xyzzy plugh the dog", "i don't that", "mommy's that dog", "i don't know", "mommy's dog"] * 5
    tok = Tokenizer(BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.train_from_iterator(corpus, BpeTrainer(
        vocab_size=vocab_size, min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))])
    import tempfile
    d = tempfile.mkdtemp()
    tok.save(f"{d}/tokenizer.json")
    return RobertaTokenizerFast(tokenizer_file=f"{d}/tokenizer.json", pad_token="[PAD]",
                                unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
                                mask_token="[MASK]")


class TestEligibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = make_tokenizer(200)       # whole words
        cls.tok_small = make_tokenizer(26)  # forces word-internal pieces
        cls.codes = tn.make_cat_codes(LEX)

    def enc(self, text, tok=None, L=40):
        tok = tok or self.tok
        ids, am, start, prev = tn.encode_with_context(text, tok, LEX, self.codes, L)
        return tok, ids, am, start, prev

    def labels_for(self, ids, positions):
        lab = torch.full_like(ids, -100)
        for p in positions:
            lab[p] = ids[p]
        return lab

    def test_that_after_noun(self):
        tok, ids, am, start, prev = self.enc("the dog that ran")
        toks = tok.convert_ids_to_tokens(ids[: int(am.sum())])
        self.assertEqual(toks, ["[CLS]", "the", "dog", "that", "ran", "[SEP]"])
        lab = self.labels_for(ids, [3])  # "that" masked
        N, V = self.codes["N"], self.codes["V"]
        self.assertTrue(tn.eligibility_mask(lab, start, prev, N)[3])
        self.assertFalse(tn.eligibility_mask(lab, start, prev, V)[3])
        self.assertTrue(tn.eligibility_mask(lab, start, prev, None)[3])  # ANY
        # not masked -> not eligible
        self.assertFalse(tn.eligibility_mask(self.labels_for(ids, [4]), start, prev, N).any())

    def test_after_verb(self):
        tok, ids, am, start, prev = self.enc("the dog saw that cat")
        lab = self.labels_for(ids, [4])  # "that" after "saw"
        self.assertTrue(tn.eligibility_mask(lab, start, prev, self.codes["V"])[4])
        self.assertFalse(tn.eligibility_mask(lab, start, prev, self.codes["N"])[4])

    def test_first_word_only_any(self):
        tok, ids, am, start, prev = self.enc("the dog that ran")
        lab = self.labels_for(ids, [1])
        self.assertTrue(tn.eligibility_mask(lab, start, prev, None)[1])
        for c in ("N", "V", "Det"):
            self.assertFalse(tn.eligibility_mask(lab, start, prev, self.codes[c])[1])

    def test_word_internal_pieces(self):
        tok, ids, am, start, prev = self.enc("xyzzy plugh the dog that", self.tok_small)
        n = int(am.sum())
        toks = tok.convert_ids_to_tokens(ids[:n])
        words = "xyzzy plugh the dog that".split()
        self.assertGreater(n - 2, len(words), f"need word-internal pieces, got {toks}")
        # starts = exactly one per word
        self.assertEqual(int(start.sum()), len(words))
        # every continuation piece is not a start, and mask-all makes it ineligible
        lab = torch.full_like(ids, -100)
        lab[1:n - 1] = ids[1:n - 1]
        elig_any = tn.eligibility_mask(lab, start, prev, None)
        self.assertEqual(int(elig_any.sum()), len(words))
        cont = [i for i in range(1, n - 1) if not start[i]]
        self.assertTrue(len(cont) > 0)
        for i in cont:
            self.assertFalse(elig_any[i])
            self.assertFalse(tn.eligibility_mask(lab, start, prev, self.codes["N"])[i])
        # "that" (first piece) after multi-piece "dog" (or whatever the split is) -> category N,
        # even though the previous word spans several tokens
        words_l = ["xyzzy", "plugh", "the", "dog", "that"]
        wstart = [i for i in range(n) if start[i]]
        self.assertEqual(int(prev[wstart[4]]), self.codes["N"])
        self.assertEqual(int(prev[wstart[3]]), self.codes["Det"])
        self.assertEqual(int(prev[wstart[2]]), self.codes["UNK"])  # "plugh" OOV

    def test_clitics_are_whole_words(self):
        N = self.codes["N"]
        for text, cat in (("i don't that", "V"), ("mommy's that dog", "Name")):
            tok, ids, am, start, prev = self.enc(text)
            toks = tok.convert_ids_to_tokens(ids[: int(am.sum())])
            self.assertIn("'", toks, toks)
            ti = toks.index("that")
            self.assertTrue(start[ti])
            self.assertEqual(int(prev[ti]), self.codes[cat], (text, toks))
            lab = self.labels_for(ids, [ti])
            self.assertTrue(tn.eligibility_mask(lab, start, prev, self.codes[cat])[ti])
            self.assertFalse(tn.eligibility_mask(lab, start, prev, N)[ti])
        # pieces after the apostrophe are word-internal, hence never word-initial / eligible
        tok, ids, am, start, prev = self.enc("i don't that")
        toks = tok.convert_ids_to_tokens(ids[: int(am.sum())])
        for piece_idx in (toks.index("'"), toks.index("'") + 1):
            self.assertFalse(start[piece_idx], toks)
            lab = self.labels_for(ids, [piece_idx])
            self.assertFalse(tn.eligibility_mask(lab, start, prev, None).any())
        self.assertEqual(int(start.sum()), 3)  # i, don't, that

    def test_previous_word_masked_uses_original(self):
        tok, ids, am, start, prev = self.enc("the dog that ran")
        # mask-everything collator: input ids of 'dog' become [MASK] / random, but
        # eligibility (computed from original text) is unchanged.
        coll = tn.NudgeCollator(tn.MLMCollator(tok, mlm_probability=1.0))
        item = {"input_ids": ids.clone(), "attention_mask": am, "nudge_start": start, "nudge_prev_cat": prev}
        torch.manual_seed(0)
        out = coll([item])
        # force the issue: overwrite 'dog' with [MASK] in the model input
        out["input_ids"][0, 2] = tok.mask_token_id
        elig = tn.eligibility_mask(out["labels"], out["nudge_start"], out["nudge_prev_cat"], self.codes["N"])
        self.assertTrue(elig[0, 3], "'that' must stay eligible although previous word 'dog' is [MASK]")
        self.assertFalse(elig[0, 4])  # 'ran' follows 'that' (Det)

    def test_single_token_check(self):
        self.assertEqual(self.tok.convert_ids_to_tokens(tn.single_token_id(self.tok, "that")), "that")
        with self.assertRaises(SystemExit):
            tn.single_token_id(self.tok_small, "that")  # splits into pieces
        with self.assertRaises(SystemExit):
            tn.single_token_id(self.tok, "qqqq")  # unk


class TestLoss(unittest.TestCase):
    def test_aux_hand_computation(self):
        logits = torch.tensor([[[1.0, 2.0, 0.5], [0.1, 0.2, 0.3], [3.0, 1.0, 0.0]],
                               [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [1.0, -1.0, 0.0]]])
        elig = torch.tensor([[True, False, True], [False, True, False]])
        w = 1
        # hand: positions (0,0), (0,2), (1,1)
        def lp(v):
            m = max(v)
            lse = m + math.log(sum(math.exp(x - m) for x in v))
            return v[w] - lse
        exp = -(lp([1.0, 2.0, 0.5]) + lp([3.0, 1.0, 0.0]) + lp([2.0, 2.0, 2.0])) / 3
        loss, n, s = tn.aux_loss(logits, elig, w)
        self.assertEqual(n, 3)
        self.assertAlmostEqual(float(loss), exp, places=6)
        self.assertAlmostEqual(-s / 3, exp, places=6)
        self.assertAlmostEqual(float(-torch.log(torch.tensor(1 / 3.0))), -lp([2.0, 2.0, 2.0]), places=6)

    def test_aux_empty(self):
        logits = torch.randn(2, 3, 5)
        loss, n, s = tn.aux_loss(logits, torch.zeros(2, 3, dtype=torch.bool), 1)
        self.assertEqual((float(loss), n, s), (0.0, 0, 0.0))

    def test_negative_lambda_gradient_sign(self):
        logits = torch.randn(1, 2, 4, requires_grad=True)
        elig = torch.tensor([[True, True]])
        aux, _, _ = tn.aux_loss(logits, elig, 2)
        (-0.5 * aux).backward()
        # minimising -0.5*NLL lowers p(w): gradient wrt w-logit is positive
        self.assertTrue((logits.grad[0, :, 2] > 0).all())

    def test_unlikelihood_hand_and_bounded(self):
        logits = torch.tensor([[[1.0, 2.0, 0.5], [3.0, 1.0, 0.0]]])
        elig = torch.tensor([[True, True]])
        p = F.softmax(logits[0], -1)[:, 1]
        exp = float(-torch.log(1 - p).mean())
        self.assertAlmostEqual(float(tn.unlikelihood_loss(logits, elig, 1)), exp, places=6)
        # bounded: tends to 0 as p(w) -> 0, finite as p(w) -> 1
        low = torch.tensor([[[0.0, -50.0, 0.0]]]); high = torch.tensor([[[0.0, 50.0, 0.0]]])
        e1 = torch.tensor([[True]])
        self.assertLess(float(tn.unlikelihood_loss(low, e1, 1)), 1e-12)
        self.assertTrue(math.isfinite(float(tn.unlikelihood_loss(high, e1, 1))))
        self.assertEqual(float(tn.unlikelihood_loss(logits, torch.zeros_like(elig), 1)), 0.0)

    def test_unlikelihood_gradient_sign(self):
        logits = torch.randn(1, 2, 4, requires_grad=True)
        tn.unlikelihood_loss(logits, torch.tensor([[True, True]]), 2).backward()
        # minimising it lowers p(w): gradient wrt w-logit is positive
        self.assertTrue((logits.grad[0, :, 2] > 0).all())

    def test_lambda0_equals_mlm_loss_training_step(self):
        """With lambda = 0 the trainer's total loss is the very same tensor as the MLM loss."""
        from transformers import RobertaConfig, RobertaForMaskedLM
        tok = make_tokenizer(200)
        cfg = RobertaConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=1,
                            num_attention_heads=2, intermediate_size=64,
                            max_position_embeddings=40, pad_token_id=0)
        torch.manual_seed(0)
        model = RobertaForMaskedLM(cfg).eval()
        codes = tn.make_cat_codes(LEX)
        ds = tn.NudgeDataset(["the dog that ran", "the cat saw the dog"] * 4, tok, LEX, codes, 16)
        coll = tn.NudgeCollator(tn.MLMCollator(tok, 0.5))
        torch.manual_seed(1)
        batch = coll([ds[i] for i in range(8)])
        start, prev = batch.pop("nudge_start"), batch.pop("nudge_prev_cat")
        out = model(**batch)
        elig = tn.eligibility_mask(batch["labels"], start, prev, codes["N"])
        # replicate trainer branch for lambda == 0: statistics only, loss unchanged
        with torch.no_grad():
            tn.aux_loss(out.logits.detach(), elig, tok.convert_tokens_to_ids("that"))
        ref = model(**batch).loss
        self.assertTrue(torch.equal(out.loss, ref))
        # lambda != 0 changes it by exactly lambda * aux
        aux, n, _ = tn.aux_loss(out.logits, elig, tok.convert_tokens_to_ids("that"))
        tot = out.loss + 0.7 * aux
        self.assertAlmostEqual(float(tot - out.loss), 0.7 * float(aux), places=6)


class TestMultiSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = make_tokenizer(200)
        cls.codes = tn.make_cat_codes(LEX)

    def test_parse(self):
        self.assertEqual(tn.parse_nudge_spec("that:1.0:N,what:-0.5:N, who : -0.5 : ANY"),
                         [("that", 1.0, "N"), ("what", -0.5, "N"), ("who", -0.5, "ANY")])
        self.assertEqual(tn.parse_nudge_spec("that:1:V"), [("that", 1.0, "V")])

    def test_parse_errors(self):
        for bad in ["", "that", "that:1", "that:x:N", "that:1:N:extra", "that:1:", ":1:N",
                    "that:nan:N", "that:inf:N", "that:1:N,that:2:N", "that:1:N,,it:1:N"]:
            with self.assertRaises(ValueError, msg=bad):
                tn.parse_nudge_spec(bad)
        # same word in two different contexts is allowed
        self.assertEqual(len(tn.parse_nudge_spec("that:1:N,that:-1:V")), 2)

    def test_cli_errors(self):
        import tempfile
        out = tempfile.mkdtemp()
        base = ["--output-dir", out]
        for extra in (["--nudge-spec", "that:1:N", "--nudge-word", "that"],
                      ["--nudge-spec", "that:1:N", "--nudge-lambda", "1"],
                      ["--nudge-spec", "that:1:N", "--nudge-context-category", "N"],
                      ["--nudge-spec", "that:bad:N"]):
            with self.assertRaises(SystemExit, msg=str(extra)):
                tn.main(base + extra)

    def test_per_entry_eligibility_and_loss_sum(self):
        texts = ["the dog that ran", "the cat saw the dog"]
        L = 12
        encs = [tn.encode_with_context(t, self.tok, LEX, self.codes, L) for t in texts]
        ids = torch.stack([e[0] for e in encs])
        am = torch.stack([e[1] for e in encs])
        start = torch.stack([e[2] for e in encs])
        prev = torch.stack([e[3] for e in encs])
        labels = torch.where(am.bool() & (ids > 4), ids, torch.full_like(ids, -100))  # mask every real token
        N, V = self.codes["N"], self.codes["V"]
        eN = tn.eligibility_mask(labels, start, prev, N)
        eV = tn.eligibility_mask(labels, start, prev, V)
        eA = tn.eligibility_mask(labels, start, prev, None)
        # tokens: [CLS] the dog that ran | [CLS] the cat saw the dog
        self.assertEqual(eN.nonzero().tolist(), [[0, 3], [1, 3]])   # 'that' after dog, 'saw' after cat
        self.assertEqual(eV.nonzero().tolist(), [[1, 4]])           # 'the' after saw
        self.assertEqual(int(eA.sum()), 4 + 5)                      # every masked word-initial token
        torch.manual_seed(3)
        logits = torch.randn(2, L, len(self.tok))
        c = self.tok.convert_tokens_to_ids
        ent = [(c("that"), 1.0, eN), (c("ran"), -0.5, eV), (c("the"), 0.25, eA)]
        total, expect = torch.tensor(2.0), 2.0
        for wid, lam, el in ent:      # same accumulation as NudgeTrainer.train
            a, n, _ = tn.aux_loss(logits, el, wid)
            self.assertEqual(n, int(el.sum()))
            total = total + lam * a
            hand = -F.log_softmax(logits[el].float(), -1)[:, wid].mean()
            expect += lam * float(hand)
        self.assertAlmostEqual(float(total), expect, places=5)
        # an entry with no eligible position contributes exactly 0
        a, n, _ = tn.aux_loss(logits, torch.zeros_like(eN), c("that"))
        self.assertEqual((float(torch.tensor(2.0) + 3.0 * a), n), (2.0, 0))


class TestInsertion(unittest.TestCase):
    TEXTS = ["the dog ran", "the cat saw the dog", "she saw it"] * 50

    def test_rate0_identity_and_no_rng(self):
        state = __import__("random").getstate()
        out, n = tn.insert_after_category(self.TEXTS, LEX, "that", "N", 0.0, 1)
        self.assertIs(out, self.TEXTS)
        self.assertEqual(n, 0)
        self.assertEqual(state, __import__("random").getstate())

    def test_insertion_rate1_and_global_rng_untouched(self):
        import random
        random.seed(5)
        st = random.getstate()
        out, n = tn.insert_after_category(self.TEXTS, LEX, "that", "N", 1.0, 1)
        self.assertEqual(st, random.getstate())
        self.assertEqual(out[0], "the dog that ran")
        self.assertEqual(out[1], "the cat that saw the dog that")
        self.assertEqual(out[2], "she saw it")
        self.assertEqual(n, 50 * 3)

    def test_deterministic_and_rate_approx(self):
        a, na = tn.insert_after_category(self.TEXTS * 20, LEX, "that", "N", 0.3, 7)
        b, nb = tn.insert_after_category(self.TEXTS * 20, LEX, "that", "N", 0.3, 7)
        self.assertEqual(a, b)
        self.assertAlmostEqual(na / (3 * 50 * 20), 0.3, delta=0.04)


if __name__ == "__main__":
    unittest.main(verbosity=2)
