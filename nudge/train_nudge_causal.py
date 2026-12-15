r"""Causal-LM version of the positional nudge (for the audit's causal positive control, exposure/external/CAUSAL_CONTROL_PLAN.md).

Same data, tokenizer, lexicon, nudge spec, eligibility rule, auxiliary losses (NLL for lambda > 0, unlikelihood for
lambda < 0), optimiser, schedule, steps and batch size as nudge/train_nudge.py; only the model is causal:
GPT-2 with the BabyBERTa sizes (4 layers, 256 hidden, 4 heads, 2048 inner, 128 positions).

Causal eligibility. In the MLM, a position is eligible if it is masked, word-initial, and the previous whitespace word
has category C; the aux loss is -log p(w) from the logits AT that position. In the causal model every position is
predicted from its left context, so a position t is eligible if it is word-initial and the previous word has
category C, and the aux loss uses the prediction for t, i.e. the logits at t-1. This is done by a wrapper whose
returned logits are shifted right by one (aligned[:, t] = logits[:, t-1]); labels at t = 0 and at padding are -100, so
train_nudge.eligibility_mask and the loss functions are reused unchanged.

Usage (Windows python 3.12, GPU): same flags as nudge/train_nudge.py, e.g.
  py -3.12 nudge/train_nudge_causal.py --output-dir DIR --seed 2101 --max-steps 50000 --batch-size 32 \
      --data-path data/subsampled/childes_50pct/ao-childes.txt --baseline-tokenizer phase1/tokenizer \
      --negative-loss unlikelihood [--nudge-spec "that:0.003:N"]
final_model/ is a plain GPT2LMHeadModel + tokenizer, scored with exposure/external/score_external.py --causal.
"""
import json, sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
import train_nudge as TN                                   # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel     # noqa: E402


class CausalWrapper(nn.Module):
    """GPT-2 LM whose returned logits are aligned to the predicted position (see module docstring)."""

    def __init__(self, lm):
        super().__init__()
        self.lm = lm

    def forward(self, input_ids, attention_mask=None, labels=None):
        out = self.lm(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        lg = out.logits
        aligned = torch.cat([torch.zeros_like(lg[:, :1]), lg[:, :-1]], dim=1)
        return SimpleNamespace(loss=out.loss, logits=aligned)

    def save_pretrained(self, d):
        self.lm.save_pretrained(d)


def causal_labels(input_ids, attention_mask):
    lab = input_ids.clone()
    lab[attention_mask == 0] = -100
    lab[:, 0] = -100                                       # the first token has no left context
    return lab


class CausalCollator:
    def __call__(self, batch):
        ids = torch.stack([b["input_ids"] for b in batch]); am = torch.stack([b["attention_mask"] for b in batch])
        out = {"input_ids": ids, "attention_mask": am, "labels": causal_labels(ids, am)}
        if "nudge_start" in batch[0]:
            out["nudge_start"] = torch.stack([b["nudge_start"] for b in batch])
            out["nudge_prev_cat"] = torch.stack([b["nudge_prev_cat"] for b in batch])
        return out


def create_causal_model(config, vocab_size, tokenizer):
    c = GPT2Config(vocab_size=vocab_size, n_positions=config.max_position_embeddings, n_embd=config.hidden_size,
                   n_layer=config.num_hidden_layers, n_head=config.num_attention_heads, n_inner=config.intermediate_size,
                   resid_pdrop=config.hidden_dropout_prob, embd_pdrop=config.hidden_dropout_prob,
                   attn_pdrop=config.attention_probs_dropout_prob,
                   bos_token_id=tokenizer.cls_token_id, eos_token_id=tokenizer.sep_token_id, pad_token_id=tokenizer.pad_token_id)
    lm = GPT2LMHeadModel(c)
    print(f"  Causal GPT-2 parameters: {sum(p.numel() for p in lm.parameters()):,}")
    return CausalWrapper(lm)


def main(argv=None):
    # Swap the MLM pieces for causal ones, then run train_nudge.main unchanged.
    holder = {}
    TN.MLMCollator = lambda tokenizer, prob: CausalCollator()
    TN.NudgeCollator = lambda base: base                   # CausalCollator already passes the nudge tensors
    orig_tok = TN.RobertaTokenizerFast

    def tok_factory(*a, **k):
        t = orig_tok(*a, **k); holder["tok"] = t; return t
    TN.RobertaTokenizerFast = tok_factory
    TN.create_model = lambda config, vocab_size: create_causal_model(config, vocab_size, holder["tok"])
    rc = TN.main(argv)
    # mark the run as causal in its config
    args = TN.build_parser().parse_args(argv)
    if args.output_dir:
        p = Path(args.output_dir) / "config.json"
        cfg = json.load(open(p)); cfg.update({"script": "nudge/train_nudge_causal.py", "model": "GPT2LMHeadModel (causal)",
                                              "causal_eligibility": "word-initial t with prev-word category C; logits at t-1"})
        json.dump(cfg, open(p, "w"), indent=2)
    return rc


if __name__ == "__main__":
    sys.exit(main())
