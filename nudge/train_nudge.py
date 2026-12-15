"""
Grammar-free positional nudge (Phase 4, step 4 / "nudge study").

Baseline BabyBERTa masked-LM training (scripts/train_babyberta.py, unchanged)
plus an optional auxiliary loss

    L_aux = lambda * mean over eligible positions of ( -log p_model(w | context) )

Eligible positions are MASKED positions (label != -100 in the MLM batch, i.e.
the 15% selected positions, including the 10% left unchanged / 10% randomised)
that are word-initial and whose previous WORD has a lexicon category equal to the
context category.  w is a single vocabulary token (e.g. "that").  The same
logits as the MLM loss are used; there is no extra forward pass, no RNG use and
no grammar.  lambda = 0 (or no --nudge-word) runs the exact baseline computation.

Negative lambda (REVISED 3 Dec 2026, after the pilot): -lambda*mean(-log p) is unbounded below (pushing
log p(w) towards -inf always lowers the loss) and the pilot run at lambda=-1 diverged (MLM loss 159).
By default (--negative-loss unlikelihood) a negative lambda instead adds
    |lambda| * mean over eligible positions of ( -log(1 - p_model(w | context)) )
(unlikelihood loss, Welleck et al. 2020), which is >= 0 and vanishes as p(w) -> 0.
--negative-loss nll reproduces the original unbounded form.  Positive lambda is unchanged.

Secondary arm (data augmentation): --insert-word w --insert-after-category C
--insert-rate r inserts w after each (whitespace-delimited) word of lexicon
category C with probability r, in the TRAINING texts only, before tokenisation.
Own RNG (random.Random(seed + INSERT_SEED_OFFSET)); r = 0 changes nothing and
touches no RNG.

Word boundaries (REVISED: whitespace words).  The tokenizer is BPE with a Whitespace pre-tokenizer and NO
word-start / continuation marker (no "Ġ", no "##", no end-of-word suffix), so
word boundaries cannot be recovered from token ids.  They are therefore taken
from the tokenizer's character offsets, mapped onto WHITESPACE-delimited words
(the same definition the insertion arm uses; "that's" and "don't" are single
words, looked up whole in the lexicon) when the dataset is built.  The previous word's category is looked up once
per sentence from the ORIGINAL text (lowercased whole word, same normalisation
as SoftLexicon: decode().strip().lower()), so it is by construction independent
of masking: if the previous word is itself masked (or randomised), its original
identity is still used.  Words absent from the lexicon get category "UNK" (one shared word_category()
function serves eligibility and insertion).  A
masked position that is not the first piece of a word is not eligible; the
first word of a sentence has no previous word and is eligible only under ANY.

Logs: training_log.json "train_losses" = MLM-only loss per logging step
(comparable with the baseline's); "total_losses" = MLM + lambda*aux.

Usage (Windows Python; see nudge/tests):
    py -3.12 nudge\\train_nudge.py --seed 2101 --nudge-word that \\
        --nudge-context-category N --nudge-lambda 0.5 ...
"""

import argparse
import importlib.util
import json
import random
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

_script_dir = Path(__file__).resolve().parent
_project_dir = _script_dir.parent
if str(_project_dir) not in sys.path:
    sys.path.insert(0, str(_project_dir))


def _import_from_file(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizerFast

# Same import mechanism as scripts/train_constrained.py.
_constrained = _import_from_file("train_constrained", _project_dir / "scripts" / "train_constrained.py")
_baseline = _constrained._baseline

BabyBERTaConfig = _baseline.BabyBERTaConfig
CHILDESDataset = _baseline.CHILDESDataset
MLMCollator = _baseline.MLMCollator
Trainer = _baseline.Trainer
create_model = _baseline.create_model
load_childes_data = _baseline.load_childes_data
set_seed = _baseline.set_seed
train_tokenizer = _baseline.train_tokenizer
load_lexicon = _constrained.load_lexicon
WANDB_AVAILABLE = _baseline.WANDB_AVAILABLE
TENSORBOARD_AVAILABLE = _baseline.TENSORBOARD_AVAILABLE
if WANDB_AVAILABLE:
    import wandb

INSERT_SEED_OFFSET = 7_000_003   # insertion RNG = random.Random(seed + this)
ANY = "ANY"


# ============================================================================
# Lexicon categories, word-level
# ============================================================================

def word_category(lexicon: dict, word: str) -> str:
    """Category of a whole word (lowercased, stripped); OOV -> 'UNK'.
    Mirrors SoftLexicon: entry['cat'] if dict else str(entry)."""
    w = word.strip().lower()
    if w not in lexicon:
        return "UNK"
    entry = lexicon[w]
    return entry.get("cat", "UNK") if isinstance(entry, dict) else str(entry)


def make_cat_codes(lexicon: dict) -> dict:
    cats = sorted({word_category(lexicon, w) for w in lexicon} | {"UNK"})
    return {c: i for i, c in enumerate(cats)}


# ============================================================================
# Insertion augmentation (training texts only)
# ============================================================================

def insert_after_category(texts, lexicon, word, category, rate, seed):
    """Insert `word` after each whitespace-delimited word of lexicon category
    `category` with probability `rate`. Returns (new_texts, n_inserted).
    rate == 0 returns the input untouched and consumes no randomness."""
    if rate == 0:
        return texts, 0
    rng = random.Random(seed + INSERT_SEED_OFFSET)
    out, n_ins = [], 0
    for t in texts:
        toks = t.split()
        new = []
        for tok in toks:
            new.append(tok)
            if word_category(lexicon, tok) == category and rng.random() < rate:
                new.append(word)
                n_ins += 1
        out.append(" ".join(new))
    return out, n_ins


# ============================================================================
# Dataset / collator carrying the (mask-independent) context information
# ============================================================================

def encode_with_context(text, tokenizer, lexicon, cat_codes, max_length):
    """Tokenise exactly as CHILDESDataset (same ids) and return also per-token:
    is_word_start (bool) and prev_cat (int8; category code of the previous
    WHITESPACE-delimited word, -1 if none / not a word start).

    Words are whitespace words (regex \\S+), the same definition the insertion arm
    uses, so "don't" and "mommy's" are single words looked up whole in the lexicon.
    A token is word-initial iff it is the first token whose character offset
    falls in a whitespace word; the tokenizer's own offsets map tokens to words."""
    enc = tokenizer(text, truncation=True, max_length=max_length,
                    padding="max_length", return_tensors="pt",
                    return_offsets_mapping=True, return_special_tokens_mask=True)
    offs = enc["offset_mapping"][0].tolist()
    special = enc["special_tokens_mask"][0].tolist()
    spans = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", text)]
    start = torch.zeros(max_length, dtype=torch.bool)
    prev = torch.full((max_length,), -1, dtype=torch.int8)
    cur_w, cur_cat, j = None, -1, 0
    n_real = int(enc["attention_mask"].sum())
    for i in range(n_real):
        if special[i]:
            continue
        o0 = offs[i][0]
        while j < len(spans) and spans[j][1] <= o0:
            j += 1
        w = j
        if w != cur_w:
            start[i] = True
            prev[i] = cur_cat
            cur_w = w
            cur_cat = cat_codes[word_category(lexicon, spans[w][2])]
    return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0), start, prev


class NudgeDataset(Dataset):
    def __init__(self, texts, tokenizer, lexicon, cat_codes, max_length=128):
        print(f"  Tokenizing {len(texts):,} sentences (with word/category info)...")
        self.items = []
        for i, text in enumerate(texts):
            ids, am, start, prev = encode_with_context(text, tokenizer, lexicon, cat_codes, max_length)
            self.items.append({"input_ids": ids, "attention_mask": am,
                               "nudge_start": start, "nudge_prev_cat": prev})
            if (i + 1) % 100000 == 0:
                print(f"    Processed {i + 1:,} sentences...")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class NudgeCollator:
    """Wraps the baseline MLMCollator unchanged (it only reads input_ids and
    attention_mask, so its RNG consumption is identical) and passes the
    mask-independent context tensors through."""

    def __init__(self, base_collator):
        self.base = base_collator

    def __call__(self, batch):
        out = self.base(batch)
        out["nudge_start"] = torch.stack([b["nudge_start"] for b in batch])
        out["nudge_prev_cat"] = torch.stack([b["nudge_prev_cat"] for b in batch])
        return out


# ============================================================================
# Eligibility and auxiliary loss
# ============================================================================

def eligibility_mask(labels, nudge_start, nudge_prev_cat, context_code):
    """Bool mask (B, T). context_code None means ANY (every masked word-initial
    position); otherwise previous word's category code must equal context_code."""
    elig = (labels != -100) & nudge_start
    if context_code is not None:
        elig = elig & (nudge_prev_cat == context_code)
    return elig


def aux_loss(logits, elig, word_id):
    """Mean over eligible positions of -log p(word_id). Returns
    (loss, n_eligible, sum_logp_detached). loss is a plain zero tensor if
    there is no eligible position."""
    n = int(elig.sum())
    if n == 0:
        return torch.zeros((), device=logits.device), 0, 0.0
    logp = F.log_softmax(logits[elig].float(), dim=-1)[:, word_id]
    return -logp.mean(), n, float(logp.detach().sum())


def unlikelihood_loss(logits, elig, word_id):
    """Mean over eligible positions of -log(1 - p(word_id)) (bounded down-nudge for negative lambda).
    Returns a plain zero tensor if there is no eligible position."""
    if int(elig.sum()) == 0:
        return torch.zeros((), device=logits.device)
    logp = F.log_softmax(logits[elig].float(), dim=-1)[:, word_id]
    # log(1 - p) = log1p(-exp(logp)); clamp keeps it finite when p -> 1
    return -torch.log1p(-logp.exp().clamp(max=1.0 - 1e-6)).mean()


def parse_nudge_spec(spec: str):
    """Parse "word:lambda:context,word:lambda:context,..." into a list of
    (word, lambda, context) tuples (context kept as a string; N, V, ANY or any
    lexicon category, validated against the lexicon by the caller).
    Raises ValueError on malformed input or duplicate (word, context) entries."""
    if spec is None or not spec.strip():
        raise ValueError("empty --nudge-spec")
    out, seen = [], set()
    for item in spec.split(","):
        parts = item.strip().split(":")
        if len(parts) != 3 or not all(x.strip() for x in parts):
            raise ValueError(f"bad nudge-spec entry {item!r}; expected word:lambda:context")
        word, lam_s, ctx = (x.strip() for x in parts)
        try:
            lam = float(lam_s)
        except ValueError:
            raise ValueError(f"bad lambda {lam_s!r} in nudge-spec entry {item!r}")
        if lam != lam or lam in (float("inf"), float("-inf")):
            raise ValueError(f"non-finite lambda in nudge-spec entry {item!r}")
        if (word, ctx) in seen:
            raise ValueError(f"duplicate nudge-spec entry for {word}:{ctx}")
        seen.add((word, ctx))
        out.append((word, lam, ctx))
    return out


# ============================================================================
# Trainer
# ============================================================================

class NudgeTrainer(Trainer):
    """`entries`: list of dicts with keys name, word_id, lam, context_code
    (None = ANY).  Total loss = mlm + sum_e lam_e * aux_e (each aux_e the mean
    over entry e's eligible positions; an entry with none contributes 0).  A
    one-entry list performs exactly the original single-word computation."""

    def __init__(self, *args, entries=None, negative_loss="unlikelihood", **kwargs):
        super().__init__(*args, **kwargs)
        self.entries = list(entries or [])
        assert negative_loss in ("unlikelihood", "nll")
        self.negative_loss = negative_loss
        self.mlm_losses, self.aux_losses, self.total_losses = [], [], []
        self.n_eligible_log, self.mean_logp_log = [], []
        # per-entry logs (name -> list per logging step)
        self.per_entry = {e["name"]: {"aux_nll": [], "n_eligible": [], "mean_logp": []}
                          for e in self.entries}

    def train(self):
        cfg = self.config
        print(f"\nStarting NUDGE training for {cfg.max_steps:,} steps...")
        for e in self.entries:
            print(f"  Nudge entry {e['name']}: word id {e['word_id']}, lambda {e['lam']}, "
                  f"context code: {'ANY' if e['context_code'] is None else e['context_code']}")
        print(f"  Warmup steps: {cfg.warmup_steps:,}  Batch size: {cfg.batch_size}  LR: {cfg.learning_rate}")

        self.model.train()
        data_iter = iter(self.train_dataloader)
        start_time = time.time()
        running_loss = running_mlm = 0.0
        running_aux = 0.0
        run_n_elig = 0
        run_logp_sum = 0.0
        num_samples = 0
        use_nudge = len(self.entries) > 0
        run_e = {e["name"]: [0.0, 0, 0.0] for e in self.entries}   # aux sum, n_elig, logp sum

        while self.global_step < cfg.max_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_dataloader)
                batch = next(data_iter)

            batch = {k: v.to(self.device) for k, v in batch.items()}
            nudge_start = batch.pop("nudge_start", None)
            nudge_prev = batch.pop("nudge_prev_cat", None)
            outputs = self.model(**batch)
            mlm_loss = outputs.loss
            loss = mlm_loss

            if use_nudge:
                for ei, ent in enumerate(self.entries):
                    elig = eligibility_mask(batch["labels"], nudge_start, nudge_prev, ent["context_code"])
                    aux_val = 0.0
                    if ent["lam"] != 0.0:
                        aux, n_e, lp_sum = aux_loss(outputs.logits, elig, ent["word_id"])
                        if n_e > 0:
                            if ent["lam"] > 0 or self.negative_loss == "nll":
                                loss = loss + ent["lam"] * aux   # one entry: mlm_loss + lam*aux, as before
                            else:   # bounded down-nudge; aux (-log p) is still what is logged
                                loss = loss + (-ent["lam"]) * unlikelihood_loss(outputs.logits, elig, ent["word_id"])
                            aux_val = float(aux.detach())
                    else:
                        # lambda == 0: statistics only, outside the graph
                        with torch.no_grad():
                            aux, n_e, lp_sum = aux_loss(outputs.logits.detach(), elig, ent["word_id"])
                            aux_val = float(aux) if n_e > 0 else 0.0
                    acc = run_e[ent["name"]]
                    acc[0] += aux_val
                    acc[1] += n_e
                    acc[2] += lp_sum
                    if ei == 0:   # legacy scalar logs = first entry (the only one in single-word runs)
                        running_aux += aux_val
                        run_n_elig += n_e
                        run_logp_sum += lp_sum

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

            running_loss += loss.item()
            running_mlm += mlm_loss.item()
            num_samples += 1
            self.global_step += 1

            if self.global_step % cfg.logging_steps == 0:
                avg_total = running_loss / num_samples
                avg_mlm = running_mlm / num_samples
                avg_aux = running_aux / num_samples           # mean over steps (0 for steps w/o eligible)
                mean_logp = (run_logp_sum / run_n_elig) if run_n_elig > 0 else float("nan")
                elapsed = time.time() - start_time
                sps = self.global_step / elapsed
                lr = self.scheduler.get_last_lr()[0]
                print(f"Step {self.global_step:>6} | Total: {avg_total:.4f} | MLM: {avg_mlm:.4f} | "
                      f"Aux(-logp): {avg_aux:.4f} | nElig: {run_n_elig} | "
                      f"mean logp(w): {mean_logp:.4f} | LR: {lr:.2e} | {sps:.1f} steps/s")
                if len(self.entries) > 1:
                    print("    per-word: " + " | ".join(
                        f"{n} aux {a / num_samples:.4f} nElig {k}" for n, (a, k, _) in run_e.items()))
                for n, (a, k, lps) in run_e.items():
                    pe = self.per_entry[n]
                    pe["aux_nll"].append(a / num_samples)
                    pe["n_eligible"].append(k)
                    pe["mean_logp"].append((lps / k) if k > 0 else float("nan"))
                    run_e[n] = [0.0, 0, 0.0]

                if self.use_wandb:
                    wandb.log({"train/loss": avg_mlm, "train/total_loss": avg_total, "train/mlm_loss": avg_mlm,
                               "train/aux_nll": avg_aux, "train/n_eligible": run_n_elig,
                               "train/mean_logp_w": mean_logp,
                               "train/learning_rate": lr}, step=self.global_step)
                if self.use_tensorboard:
                    self.tb_writer.add_scalar("train/loss", avg_mlm, self.global_step)
                    self.tb_writer.add_scalar("train/mlm_loss", avg_mlm, self.global_step)
                    self.tb_writer.add_scalar("train/aux_nll", avg_aux, self.global_step)
                    self.tb_writer.add_scalar("train/mean_logp_w", mean_logp, self.global_step)

                self.train_losses.append(avg_mlm)      # MLM-only, as the baseline at lambda=0
                self.total_losses.append(avg_total)
                self.mlm_losses.append(avg_mlm)
                self.aux_losses.append(avg_aux)
                self.n_eligible_log.append(run_n_elig)
                self.mean_logp_log.append(mean_logp)
                running_loss = running_mlm = running_aux = 0.0
                run_n_elig = 0
                run_logp_sum = 0.0
                num_samples = 0

            if self.global_step % cfg.eval_steps == 0:
                val_loss = self.evaluate()
                if self.use_wandb:
                    wandb.log({"val/loss": val_loss}, step=self.global_step)
                if self.use_tensorboard:
                    self.tb_writer.add_scalar("val/loss", val_loss, self.global_step)
                self.model.train()

            if self.global_step % cfg.save_steps == 0:
                self.save_checkpoint()

        self.save_checkpoint(final=True)
        print(f"\nTraining complete in {(time.time() - start_time) / 3600:.2f} hours")
        return self.train_losses


# ============================================================================
# Main
# ============================================================================

def _git_info():
    info = {}
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "-C", str(_project_dir), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
        info["git_dirty_tracked"] = bool(subprocess.check_output(
            ["git", "-C", str(_project_dir), "status", "--porcelain", "-uno"], text=True,
            stderr=subprocess.DEVNULL).strip())
    except Exception as e:  # git missing, UNC path trouble, ...
        info["git_commit"] = f"unavailable ({type(e).__name__})"
    return info


def single_token_id(tokenizer, word):
    ids = tokenizer.encode(word, add_special_tokens=False)
    if len(ids) != 1 or ids[0] == tokenizer.unk_token_id:
        raise SystemExit(f"ERROR: nudge word {word!r} is not a single vocabulary token "
                         f"(encodes to {ids}: {tokenizer.convert_ids_to_tokens(ids)})")
    return ids[0]


def build_parser():
    p = argparse.ArgumentParser(description="Train BabyBERTa with a grammar-free positional nudge")
    # Baseline args (same defaults/semantics as scripts/train_babyberta.py)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-path", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--max-steps", type=int, default=100000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--tensorboard", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--resume", type=str, default=None, help="Accepted for parity; ignored as in the baseline")
    p.add_argument("--baseline-tokenizer", type=str, default=None)
    # train_constrained.py parity (baseline has no CLI for it; its config default is 1000)
    p.add_argument("--save-steps", type=int, default=1000)
    p.add_argument("--lexicon-path", type=str, default=None)
    # Nudge
    p.add_argument("--nudge-word", type=str, default=None,
                   help="single-token word w whose probability is nudged, e.g. that")
    p.add_argument("--nudge-lambda", type=float, default=None,
                   help="weight of mean(-log p(w)) at eligible masked positions; may be negative")
    p.add_argument("--nudge-context-category", type=str, default=None,
                   help="lexicon category of the previous word (N, V, ...) or ANY (every masked "
                        "word-initial position); default N")
    p.add_argument("--nudge-spec", type=str, default=None,
                   help='several nudged words: "word:lambda:context,..." e.g. '
                        '"that:1.0:N,what:-0.5:N,who:-0.5:N" (context N, V, ANY or any lexicon '
                        "category). Mutually exclusive with --nudge-word/-lambda/-context-category")
    p.add_argument("--negative-loss", choices=["unlikelihood", "nll"], default="unlikelihood",
                   help="loss for negative lambda: unlikelihood |lambda|*mean(-log(1-p(w))) (default, bounded) "
                        "or nll lambda*mean(-log p(w)) (original, unbounded; diverged in the pilot)")
    # Insertion arm
    p.add_argument("--insert-word", type=str, default=None)
    p.add_argument("--insert-after-category", type=str, default="N")
    p.add_argument("--insert-rate", type=float, default=0.0)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    set_seed(args.seed)
    print(f"Random seed: {args.seed}")

    data_path = Path(args.data_path) if args.data_path else _project_dir / "data" / "raw" / "ao-childes.txt"
    lexicon_path = Path(args.lexicon_path) if args.lexicon_path else _project_dir / "data" / "lexicon" / "lexicon.json"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else \
        _project_dir / "results" / "checkpoints" / f"nudge_seed{args.seed}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Data path: {data_path}\nOutput directory: {output_dir}")

    if args.nudge_spec is not None and (args.nudge_word is not None or args.nudge_lambda is not None
                                        or args.nudge_context_category is not None):
        raise SystemExit("ERROR: --nudge-spec cannot be combined with --nudge-word/--nudge-lambda/"
                         "--nudge-context-category")
    if args.nudge_spec is None:
        if args.nudge_word is None and args.nudge_lambda not in (None, 0.0):
            raise SystemExit("ERROR: --nudge-lambda != 0 requires --nudge-word")
        spec_entries = [] if args.nudge_word is None else [
            (args.nudge_word, 0.0 if args.nudge_lambda is None else args.nudge_lambda,
             "N" if args.nudge_context_category is None else args.nudge_context_category)]
    else:
        try:
            spec_entries = parse_nudge_spec(args.nudge_spec)
        except ValueError as e:
            raise SystemExit(f"ERROR: {e}")
    if args.insert_rate != 0.0 and args.insert_word is None:
        raise SystemExit("ERROR: --insert-rate != 0 requires --insert-word")
    if not (0.0 <= args.insert_rate <= 1.0):
        raise SystemExit("ERROR: --insert-rate must be in [0, 1]")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    config = BabyBERTaConfig(max_steps=args.max_steps, batch_size=args.batch_size,
                             save_steps=args.save_steps)

    # Lexicon (needed for context categories and for insertion)
    lexicon = load_lexicon(lexicon_path)
    cat_codes = make_cat_codes(lexicon)
    use_nudge_data = len(spec_entries) > 0
    for _w, _l, ctx in spec_entries:
        if ctx != ANY and ctx not in cat_codes:
            raise SystemExit(f"ERROR: unknown category {ctx!r}; have {sorted(cat_codes)}")
    if args.insert_word is not None and args.insert_after_category not in cat_codes:
        raise SystemExit(f"ERROR: unknown category {args.insert_after_category!r}")

    # Config (baseline keys first, then nudge keys)
    full_config = {
        **config.to_dict(),
        "seed": args.seed,
        "nudge_word": args.nudge_word,
        "nudge_lambda": args.nudge_lambda,
        "nudge_context_category": args.nudge_context_category,
        "nudge_spec": args.nudge_spec,
        "nudge_entries": [{"word": w, "lambda": l, "context": c} for w, l, c in spec_entries],
        "negative_loss": args.negative_loss,
        "insert_word": args.insert_word,
        "insert_after_category": args.insert_after_category,
        "insert_rate": args.insert_rate,
        "insert_seed_offset": INSERT_SEED_OFFSET,
        "lexicon_path": str(lexicon_path),
        "data_path": str(data_path),
        "baseline_tokenizer": args.baseline_tokenizer,
        "script": "nudge/train_nudge.py",
        **_git_info(),
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(full_config, f, indent=2)

    # Data
    texts = load_childes_data(data_path)
    split_idx = int(len(texts) * config.train_split)
    train_texts, val_texts = texts[:split_idx], texts[split_idx:]
    print(f"Train: {len(train_texts):,} | Val: {len(val_texts):,}")

    # Tokenizer
    if args.baseline_tokenizer:
        tokenizer_path = Path(args.baseline_tokenizer)
        print(f"\nUsing pre-trained tokenizer from {tokenizer_path}")
    else:
        tokenizer_path = train_tokenizer(train_texts, config.vocab_size, output_dir / "tokenizer")
    tokenizer = RobertaTokenizerFast(
        tokenizer_file=f"{tokenizer_path}/tokenizer.json",
        pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]")
    print(f"Tokenizer vocab size: {len(tokenizer)}")

    entries = []
    for w, l, ctx in spec_entries:
        entries.append({"name": f"{w}:{ctx}", "word": w, "word_id": single_token_id(tokenizer, w),
                        "lam": l, "context_code": None if ctx == ANY else cat_codes[ctx]})
    if args.insert_word is not None:
        single_token_id(tokenizer, args.insert_word)

    # Insertion augmentation (own RNG; training texts only)
    if args.insert_word is not None:
        train_texts, n_ins = insert_after_category(
            train_texts, lexicon, args.insert_word, args.insert_after_category,
            args.insert_rate, args.seed)
        print(f"Inserted {n_ins:,} copies of {args.insert_word!r} after "
              f"{args.insert_after_category} words (rate {args.insert_rate})")
        full_config["n_inserted"] = n_ins
        with open(output_dir / "config.json", "w") as f:
            json.dump(full_config, f, indent=2)

    # Datasets. Train carries context info only when a nudge is requested; with
    # no nudge the baseline dataset/collator are used verbatim.
    print("\nCreating training dataset...")
    if use_nudge_data:
        train_dataset = NudgeDataset(train_texts, tokenizer, lexicon, cat_codes, config.max_seq_length)
    else:
        train_dataset = CHILDESDataset(train_texts, tokenizer, config.max_seq_length)
    print("Creating validation dataset...")
    val_dataset = CHILDESDataset(val_texts, tokenizer, config.max_seq_length)

    collator = MLMCollator(tokenizer, config.mlm_probability)
    train_collator = NudgeCollator(collator) if use_nudge_data else collator
    pin = device.type == "cuda"
    train_dataloader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True,
                                  collate_fn=train_collator, num_workers=0, pin_memory=pin)
    val_dataloader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False,
                                collate_fn=collator, num_workers=0, pin_memory=pin)

    model = create_model(config, len(tokenizer))

    use_wandb = args.wandb and not args.no_wandb and WANDB_AVAILABLE
    use_tensorboard = args.tensorboard and TENSORBOARD_AVAILABLE
    if use_wandb:
        wandb.init(project="owcd", name=f"nudge-seed{args.seed}", config=full_config)

    trainer = NudgeTrainer(
        model=model, tokenizer=tokenizer, train_dataloader=train_dataloader,
        val_dataloader=val_dataloader, config=config, device=device, output_dir=output_dir,
        use_wandb=use_wandb, use_tensorboard=use_tensorboard, seed=args.seed,
        entries=entries, negative_loss=args.negative_loss)

    train_losses = trainer.train()

    with open(output_dir / "training_log.json", "w") as f:
        json.dump({
            "train_losses": train_losses,
            "total_losses": trainer.total_losses,
            "mlm_losses": trainer.mlm_losses,
            "aux_nll": trainer.aux_losses,
            "n_eligible": trainer.n_eligible_log,
            "mean_logp_w": trainer.mean_logp_log,
            "final_step": trainer.global_step,
            "best_val_loss": trainer.best_val_loss,
            "nudge_word": args.nudge_word,
            "nudge_lambda": args.nudge_lambda,
            "nudge_context_category": args.nudge_context_category,
            "nudge_spec": args.nudge_spec,
            "nudge_entries": full_config["nudge_entries"],
            "per_word": trainer.per_entry,
            "negative_loss": args.negative_loss,
        }, f, indent=2)
    if use_wandb:
        wandb.finish()
    print(f"\nTraining complete! Checkpoints saved to: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
