"""
Phase 4: Grammar-Constrained BabyBERTa Training (v2 — optimized)
scripts/train_constrained.py

Combines MLM loss with differentiable grammar loss:
    L = L_MLM + lambda * L_grammar

Speed optimizations over v1:
    1. --grammar-every-n-steps: only compute grammar loss every N steps
       (MLM-only steps run at baseline speed ~21 steps/s)
    2. --max-grammar-words 12: CKY is O(n³), 12 vs 20 = 0.22x compute
    3. Only compute soft lexicon for sampled batch items (not full batch)
    4. Skip grammar entirely for very short sentences (<2 words)

Usage:
    # Fast mode (~15 steps/s average): grammar every 4 steps
    py -3.12 scripts/train_constrained.py --seed 42 --lambda-constraint 0.1 --grammar-every-n-steps 4

    # Original mode (~1.2 steps/s): grammar every step
    py -3.12 scripts/train_constrained.py --seed 42 --lambda-constraint 0.1 --grammar-every-n-steps 1
"""

import argparse
import importlib.util
import json
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

# ---- Fix import paths ----
_script_dir = Path(__file__).resolve().parent
_project_dir = _script_dir.parent
if str(_project_dir) not in sys.path:
    sys.path.insert(0, str(_project_dir))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Import from baseline trainer via importlib (scripts/ is not a package)
def _import_from_file(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_baseline = _import_from_file("train_babyberta", _script_dir / "train_babyberta.py")

BabyBERTaConfig = _baseline.BabyBERTaConfig
CHILDESDataset = _baseline.CHILDESDataset
MLMCollator = _baseline.MLMCollator
Trainer = _baseline.Trainer
create_model = _baseline.create_model
load_childes_data = _baseline.load_childes_data
set_seed = _baseline.set_seed
train_tokenizer = _baseline.train_tokenizer

try:
    from transformers import RobertaTokenizerFast
except ImportError:
    print("ERROR: transformers not installed")
    sys.exit(1)

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

# Grammar imports
from src.grammar.pcfg import PCFG, build_toy_grammar, build_toy_lexicon
from src.grammar.inside_outside import DifferentiableInsideAlgorithm, GrammarScorer

logger = logging.getLogger(__name__)


# ============================================================================
# Soft Lexicon: BPE tokens → grammar category distributions
# ============================================================================

class SoftLexicon:
    """
    Maps BPE token probabilities to grammar category distributions.

    This is the critical bridge for gradient flow:
        model logits → token probs → soft category probs → grammar score

    Instead of hard lookup (word → single category), we use a
    category-membership matrix so gradients flow through matrix
    multiplication back to the model.

    For each word position:
        category_probs[c] = sum over tokens t: P(t | model) * M[t, c]

    where M[t, c] = 1 if token t maps to category c, else 0.
    This matrix multiply is differentiable.
    """

    def __init__(
        self,
        lexicon: dict,
        tokenizer: RobertaTokenizerFast,
        grammar: PCFG,
        device: torch.device,
    ):
        self.tokenizer = tokenizer
        self.device = device
        self.lexicon = lexicon

        # Build nonterminal index matching grammar's inside algorithm
        self.nt_to_idx = grammar.get_nonterminal_index()
        self.num_nts = len(self.nt_to_idx)

        # Terminal categories from grammar
        self.terminal_cats = grammar.terminals

        # Build the token-to-category matrix: shape (vocab_size, num_nts)
        self._build_category_matrix()

    def _build_category_matrix(self):
        """
        Build M[token_id, category_idx] matrix.

        For each token in the BPE vocabulary, determine which grammar
        category it maps to. Multi-token words are handled at decode time,
        so here we map individual tokens that correspond to complete words.
        """
        vocab_size = len(self.tokenizer)
        M = torch.zeros(vocab_size, self.num_nts, device=self.device)

        # Get UNK category index (fallback — matches any terminal)
        unk_idx = self.nt_to_idx.get("UNK")

        mapped = 0
        unmapped = 0

        for token_id in range(vocab_size):
            token_str = self.tokenizer.decode([token_id]).strip().lower()

            # Skip special tokens
            if token_str in {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
                             "<pad>", "<unk>", "<s>", "</s>", "<mask>", ""}:
                if unk_idx is not None:
                    M[token_id, unk_idx] = 1.0
                continue

            # Look up in lexicon
            if token_str in self.lexicon:
                entry = self.lexicon[token_str]
                cat = entry.get("cat", "UNK") if isinstance(entry, dict) else str(entry)
                cat_idx = self.nt_to_idx.get(cat)
                if cat_idx is not None:
                    M[token_id, cat_idx] = 1.0
                    mapped += 1
                elif unk_idx is not None:
                    M[token_id, unk_idx] = 1.0
                    unmapped += 1
            else:
                # OOV: assign UNK (permissive — grammar still scores structure)
                if unk_idx is not None:
                    M[token_id, unk_idx] = 1.0
                unmapped += 1

        self.category_matrix = M  # (vocab_size, num_nts)
        print(f"  SoftLexicon: {mapped} tokens mapped, {unmapped} unmapped/UNK "
              f"(vocab={vocab_size}, categories={self.num_nts})")

    def get_category_probs_for_item(
        self,
        logits_item: torch.Tensor,
        attention_mask_item: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """
        Convert model logits for a SINGLE batch item to category log-probs.

        Args:
            logits_item: (seq_len, vocab_size)
            attention_mask_item: (seq_len,)

        Returns:
            log_cat_probs: (num_words, num_nts) in log-space, or None
        """
        mask = attention_mask_item.bool()
        active_logits = logits_item[mask]  # (active_len, vocab_size)

        # Skip [CLS] at start and [SEP] at end
        if active_logits.shape[0] < 3:
            return None
        word_logits = active_logits[1:-1]  # (num_words, vocab_size)

        if word_logits.shape[0] == 0:
            return None

        # Softmax → matmul → log  (the differentiable chain)
        token_probs = F.softmax(word_logits, dim=-1)       # (num_words, vocab_size)
        cat_probs = token_probs @ self.category_matrix      # (num_words, num_nts)
        log_cat_probs = torch.log(cat_probs + 1e-30)        # (num_words, num_nts)

        return log_cat_probs


# ============================================================================
# Constrained Trainer (v2 — optimized)
# ============================================================================

class ConstrainedTrainer(Trainer):
    """
    Training loop with combined MLM + grammar loss.

    v2 optimizations:
    - grammar_every_n_steps: skip grammar on most steps for speed
    - Only compute soft lexicon for sampled items (not full batch)
    - Lower default max_grammar_words (12 vs 20)
    """

    def __init__(
        self,
        model,
        tokenizer: RobertaTokenizerFast,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader],
        config: BabyBERTaConfig,
        device: torch.device,
        output_dir: Path,
        grammar: PCFG,
        lexicon: dict,
        lambda_constraint: float = 0.1,
        grammar_sample_ratio: float = 0.25,
        max_grammar_words: int = 12,
        grammar_every_n_steps: int = 4,
        use_wandb: bool = False,
        use_tensorboard: bool = False,
        seed: int = 42,
        aux_mode: str = "grammar",
        unary_mode: str = "legacy",
    ):
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            config=config,
            device=device,
            output_dir=output_dir,
            use_wandb=use_wandb,
            use_tensorboard=use_tensorboard,
            seed=seed,
        )

        self.lambda_constraint = lambda_constraint
        self.grammar_sample_ratio = grammar_sample_ratio
        self.max_grammar_words = max_grammar_words
        self.grammar_every_n_steps = grammar_every_n_steps
        self.aux_mode = aux_mode

        # Build grammar components
        self.grammar = grammar
        self.soft_lexicon = SoftLexicon(lexicon, tokenizer, grammar, device)

        # Inside algorithm
        self.unary_mode = unary_mode
        self.inside_algo = DifferentiableInsideAlgorithm(
            grammar=grammar,
            lexicon_map=lexicon,
            device=str(device),
            unary_mode=unary_mode,
        )

        # Additional tracking
        self.grammar_losses = []
        self.mlm_losses = []
        self._last_grammar_metrics = {"scored": 0, "attempted": 0, "mean_log_prob": 0.0}
        # Mixed precision for speed (grammar loss stays fp32)
        self.scaler = torch.amp.GradScaler("cuda")

    def _reconstruct_words_single(self, input_ids: torch.Tensor,
                                   attention_mask: torch.Tensor) -> list[str]:
        """Reconstruct word sequence for a single batch item."""
        mask = attention_mask.bool()
        token_ids = input_ids[mask].tolist()

        if len(token_ids) >= 2:
            token_ids = token_ids[1:-1]  # strip CLS/SEP

        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        words = text.strip().split()

        if len(words) > self.max_grammar_words:
            words = words[:self.max_grammar_words]

        return words

    def _compute_grammar_loss(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        Compute grammar loss with gradient flow through soft lexicon.

        v2: Only computes soft lexicon for sampled items, not full batch.
        """
        batch_size = logits.shape[0]

        # Subsample batch
        num_to_score = max(1, int(batch_size * self.grammar_sample_ratio))
        indices = torch.randperm(batch_size)[:num_to_score]

        log_probs = []
        scored = 0

        for idx in indices:
            idx_val = idx.item()

            # Reconstruct words for this item only
            words = self._reconstruct_words_single(
                input_ids[idx_val], attention_mask[idx_val]
            )

            # Skip short sentences
            if len(words) < 2:
                continue

            # Compute soft category probs for this item only (not full batch)
            cat_probs = self.soft_lexicon.get_category_probs_for_item(
                logits[idx_val], attention_mask[idx_val]
            )
            if cat_probs is None:
                continue

            # Align lengths
            n_words = len(words)
            n_cats = cat_probs.shape[0]

            if n_cats < n_words:
                words = words[:n_cats]
                n_words = n_cats
            elif n_cats > n_words:
                cat_probs = cat_probs[:n_words]

            # Run inside algorithm
            try:
                lp = self.inside_algo.compute_inside(words, initial_scores=cat_probs)
                if torch.isfinite(lp):
                    log_probs.append(lp)
                    scored += 1
            except Exception as e:
                logger.debug(f"Grammar scoring failed: {e}")
                continue

        # Compute loss
        if log_probs:
            stacked = torch.stack(log_probs)
            PENALTY = torch.tensor(-50.0, device=self.device)
            finite_mask = stacked > -1e8
            stacked = torch.where(finite_mask, stacked, PENALTY)
            grammar_loss = -stacked.mean()
            mean_lp = stacked.mean().item()
        else:
            grammar_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
            mean_lp = 0.0

        metrics = {
            "scored": scored,
            "attempted": num_to_score,
            "mean_log_prob": mean_lp,
        }

        return grammar_loss, metrics

    def _compute_category_loss(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        Phase 1 control (--aux-mode category): category supervision with no grammar.

        Uses the same soft-lexicon pathway, batch subsample, step schedule and
        position window as the grammar loss, but replaces the inside algorithm
        with a per-position target: the predicted category distribution at
        position i should put its mass on the lexicon category of the token
        that is actually there. No rule of the PCFG is involved.

        Loss per sentence is summed over positions (as a sentence log-probability
        is), then averaged over sentences. Positions whose token has no lexicon
        category (sub-word pieces, unknown words) are skipped.
        """
        batch_size = logits.shape[0]
        num_to_score = max(1, int(batch_size * self.grammar_sample_ratio))
        indices = torch.randperm(batch_size)[:num_to_score]

        unk_idx = self.soft_lexicon.nt_to_idx.get("UNK")
        # Original tokens: labels hold them at masked positions, input_ids elsewhere.
        true_ids = torch.where(labels != -100, labels, input_ids)

        sentence_losses = []
        scored = 0
        positions = 0

        for idx in indices:
            idx_val = idx.item()

            log_cat_probs = self.soft_lexicon.get_category_probs_for_item(
                logits[idx_val], attention_mask[idx_val]
            )
            if log_cat_probs is None:
                continue

            mask = attention_mask[idx_val].bool()
            tok = true_ids[idx_val][mask][1:-1]                 # strip CLS/SEP
            n = min(tok.shape[0], log_cat_probs.shape[0], self.max_grammar_words)
            if n < 2:
                continue
            tok = tok[:n]

            target = self.soft_lexicon.category_matrix[tok].argmax(dim=-1)   # (n,)
            known = self.soft_lexicon.category_matrix[tok].sum(dim=-1) > 0
            if unk_idx is not None:
                known = known & (target != unk_idx)
            if not known.any():
                continue

            picked = log_cat_probs[:n].gather(1, target.unsqueeze(1)).squeeze(1)
            sentence_losses.append(-(picked[known]).sum())
            scored += 1
            positions += int(known.sum().item())

        if sentence_losses:
            category_loss = torch.stack(sentence_losses).mean()
            mean_lp = -category_loss.item()
        else:
            category_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
            mean_lp = 0.0

        metrics = {
            "scored": scored,
            "attempted": num_to_score,
            "mean_log_prob": mean_lp,
            "positions": positions,
        }
        return category_loss, metrics

    def train(self):
        """
        Run constrained training loop.

        On grammar steps: L = L_MLM + lambda * L_grammar  (~1.2 steps/s)
        On MLM-only steps: L = L_MLM                       (~21 steps/s)

        Effective average speed ≈ baseline_speed * (N-1)/N + grammar_speed * 1/N
        With N=4: ~0.75 * 21 + 0.25 * 1.2 ≈ 16 steps/s
        """
        print(f"\nStarting CONSTRAINED training for {self.config.max_steps:,} steps...")
        print(f"  Lambda (grammar weight): {self.lambda_constraint}")
        print(f"  Grammar every N steps: {self.grammar_every_n_steps}")
        print(f"  Grammar sample ratio: {self.grammar_sample_ratio} "
              f"(~{max(1, int(self.config.batch_size * self.grammar_sample_ratio))} "
              f"sentences/grammar-step)")
        print(f"  Max grammar words: {self.max_grammar_words}")
        print(f"  Warmup steps: {self.config.warmup_steps:,}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Learning rate: {self.config.learning_rate}")

        self.model.train()
        data_iter = iter(self.train_dataloader)

        start_time = time.time()
        running_mlm_loss = 0.0
        running_grammar_loss = 0.0
        running_total_loss = 0.0
        num_samples = 0
        grammar_steps_in_window = 0

        while self.global_step < self.config.max_steps:
            # Get next batch
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_dataloader)
                batch = next(data_iter)

            batch = {k: v.to(self.device) for k, v in batch.items()}

            # ---- Decide: grammar step or MLM-only step ----
            is_grammar_step = (self.global_step % self.grammar_every_n_steps == 0)

            # ---- Forward pass (mixed precision) ----
            with torch.amp.autocast("cuda"):
                outputs = self.model(**batch)
                mlm_loss = outputs.loss

            if is_grammar_step:
                # ---- Grammar loss (expensive) ----
                if self.aux_mode == "category":
                    grammar_loss, grammar_metrics = self._compute_category_loss(
                        logits=outputs.logits.float(),
                        input_ids=batch['input_ids'],
                        labels=batch['labels'],
                        attention_mask=batch['attention_mask'],
                    )
                else:
                    grammar_loss, grammar_metrics = self._compute_grammar_loss(
                        logits=outputs.logits.float(),
                        input_ids=batch['input_ids'],
                        attention_mask=batch['attention_mask'],
                    )
                # Scale lambda by N to preserve total grammar gradient contribution
                # across training. Without this, grammar gets 1/N the total signal.
                effective_lambda = self.lambda_constraint * self.grammar_every_n_steps
                total_loss = mlm_loss + effective_lambda * grammar_loss

                self._last_grammar_metrics = grammar_metrics
                running_grammar_loss += grammar_loss.item()
                grammar_steps_in_window += 1
            else:
                # ---- MLM only (fast) ----
                total_loss = mlm_loss

            # ---- Backward + optimize (mixed precision) ----
            self.scaler.scale(total_loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_grad_norm,
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.optimizer.zero_grad()

            # ---- Tracking ----
            running_mlm_loss += mlm_loss.item()
            running_total_loss += total_loss.item()
            num_samples += 1
            self.global_step += 1

            # ---- Logging ----
            if self.global_step % self.config.logging_steps == 0:
                avg_mlm = running_mlm_loss / num_samples
                avg_total = running_total_loss / num_samples
                avg_grammar = (running_grammar_loss / grammar_steps_in_window
                               if grammar_steps_in_window > 0 else 0.0)
                elapsed = time.time() - start_time
                steps_per_sec = self.global_step / elapsed
                lr = self.scheduler.get_last_lr()[0]
                gm = self._last_grammar_metrics

                print(
                    f"Step {self.global_step:>6} | "
                    f"Total: {avg_total:.4f} | "
                    f"MLM: {avg_mlm:.4f} | "
                    f"Grammar: {avg_grammar:.4f} (λ={self.lambda_constraint}, "
                    f"every {self.grammar_every_n_steps}) | "
                    f"LR: {lr:.2e} | "
                    f"Speed: {steps_per_sec:.1f} steps/s | "
                    f"Scored: {gm['scored']}/{gm['attempted']}"
                )

                if self.use_wandb:
                    wandb.log({
                        "train/total_loss": avg_total,
                        "train/mlm_loss": avg_mlm,
                        "train/grammar_loss": avg_grammar,
                        "train/learning_rate": lr,
                        "train/steps_per_second": steps_per_sec,
                        "train/grammar_scored": gm["scored"],
                        "train/mean_grammar_log_prob": gm["mean_log_prob"],
                    }, step=self.global_step)

                if self.use_tensorboard:
                    self.tb_writer.add_scalar("train/total_loss", avg_total, self.global_step)
                    self.tb_writer.add_scalar("train/mlm_loss", avg_mlm, self.global_step)
                    self.tb_writer.add_scalar("train/grammar_loss", avg_grammar, self.global_step)
                    self.tb_writer.add_scalar("train/speed_steps_per_sec", steps_per_sec, self.global_step)

                self.train_losses.append(avg_total)
                self.mlm_losses.append(avg_mlm)
                self.grammar_losses.append(avg_grammar)

                running_mlm_loss = 0.0
                running_grammar_loss = 0.0
                running_total_loss = 0.0
                num_samples = 0
                grammar_steps_in_window = 0

            # ---- Evaluation ----
            if self.global_step % self.config.eval_steps == 0:
                val_loss = self.evaluate()
                if self.use_wandb:
                    wandb.log({"val/loss": val_loss}, step=self.global_step)
                if self.use_tensorboard:
                    self.tb_writer.add_scalar("val/loss", val_loss, self.global_step)
                self.model.train()

            # ---- Checkpointing ----
            if self.global_step % self.config.save_steps == 0:
                self.save_checkpoint()

        # Final save
        self.save_checkpoint(final=True)

        total_time = time.time() - start_time
        print(f"\nConstrained training complete in {total_time/3600:.2f} hours")

        return self.train_losses

    def save_checkpoint(self, best: bool = False, final: bool = False):
        """Save checkpoint with constrained training metadata."""
        super().save_checkpoint(best=best, final=final)

        if best:
            save_dir = self.output_dir / "best_model"
        elif final:
            save_dir = self.output_dir / "final_model"
        else:
            save_dir = self.output_dir / f"checkpoint-{self.global_step}"

        constrained_state = {
            "lambda_constraint": self.lambda_constraint,
            "grammar_sample_ratio": self.grammar_sample_ratio,
            "max_grammar_words": self.max_grammar_words,
            "grammar_every_n_steps": self.grammar_every_n_steps,
            "mlm_losses": self.mlm_losses,
            "grammar_losses": self.grammar_losses,
        }
        torch.save(constrained_state, save_dir / "constrained_state.pt")


# ============================================================================
# Main
# ============================================================================

def load_lexicon(lexicon_path: Path) -> dict:
    """Load lexicon JSON file."""
    with open(lexicon_path, "r") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Train Grammar-Constrained BabyBERTa (v2 — optimized)"
    )

    # Inherited args
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--tensorboard", action="store_true")

    # Constrained-specific args
    parser.add_argument("--lambda-constraint", type=float, default=0.1,
                        help="Weight for grammar loss (lambda)")
    parser.add_argument("--grammar-phase", type=int, default=1, choices=[1, 2],
                        help="Grammar phase: 1=phrase structure, 2=+agreement")
    parser.add_argument("--lexicon-path", type=str, default=None,
                        help="Path to lexicon JSON file")
    parser.add_argument("--grammar-sample-ratio", type=float, default=0.25,
                        help="Fraction of batch to score with grammar")
    parser.add_argument("--max-grammar-words", type=int, default=12,
                        help="Max sentence length for grammar scoring (CKY is O(n³))")
    parser.add_argument("--grammar-every-n-steps", type=int, default=4,
                        help="Compute grammar loss every N steps (1=every step, 4=recommended)")
    parser.add_argument("--save-steps", type=int, default=1000,
                        help="Save checkpoint every N steps")
    parser.add_argument("--baseline-tokenizer", type=str, default=None,
                        help="Path to pre-trained tokenizer from baseline run")
    parser.add_argument("--aux-mode", type=str, default="grammar",
                        choices=["grammar", "category"],
                        help="grammar = PCFG inside loss (original behaviour); "
                             "category = category supervision without any grammar "
                             "(Phase 1 control)")
    parser.add_argument("--unary-mode", type=str, default="legacy",
                        choices=["legacy", "correct"],
                        help="legacy = unary rules as scored in every run up to "
                             "Phase 1A (each counted five times); correct = exact "
                             "unary closure, i.e. the stated grammar (Phase 2)")

    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)
    print(f"Random seed: {args.seed}")

    # Paths
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent

    data_path = Path(args.data_path) if args.data_path else \
                project_dir / "data" / "raw" / "ao-childes.txt"

    lexicon_path = Path(args.lexicon_path) if args.lexicon_path else \
                   project_dir / "data" / "lexicon" / "lexicon.json"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lam_str = f"{args.lambda_constraint}".replace(".", "p")
    output_dir = Path(args.output_dir) if args.output_dir else \
                 project_dir / "results" / "checkpoints" / \
                 f"constrained_lam{lam_str}_phase{args.grammar_phase}_seed{args.seed}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("GRAMMAR-CONSTRAINED BABYBERTA TRAINING (v2 — optimized)")
    print("=" * 70)
    print(f"  Lambda: {args.lambda_constraint}")
    print(f"  Grammar phase: {args.grammar_phase}")
    print(f"  Grammar every N steps: {args.grammar_every_n_steps}")
    print(f"  Lexicon: {lexicon_path}")
    print(f"  Data: {data_path}")
    print(f"  Output: {output_dir}")
    print(f"  Grammar sample ratio: {args.grammar_sample_ratio}")
    print(f"  Max grammar words: {args.max_grammar_words}")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ---- Build Grammar ----
    print("\nBuilding grammar...")
    grammar = PCFG()
    if args.grammar_phase == 1:
        grammar.build_phase1_grammar()
    elif args.grammar_phase == 2:
        print("  WARNING: Phase 2 grammar not yet implemented, using Phase 1")
        grammar.build_phase1_grammar()
    print(grammar.summary())

    # ---- Load Lexicon ----
    print(f"\nLoading lexicon from {lexicon_path}...")
    if not lexicon_path.exists():
        print(f"  ERROR: Lexicon not found at {lexicon_path}")
        print(f"  Run lexicon construction first (Phase 2)")
        print(f"  Or use --lexicon-path to specify location")
        sys.exit(1)
    lexicon = load_lexicon(lexicon_path)
    print(f"  Loaded {len(lexicon)} entries")

    # ---- Config ----
    config = BabyBERTaConfig(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        save_steps=args.save_steps,
    )

    # Save full config
    full_config = {
        **config.to_dict(),
        "lambda_constraint": args.lambda_constraint,
        "grammar_phase": args.grammar_phase,
        "grammar_sample_ratio": args.grammar_sample_ratio,
        "max_grammar_words": args.max_grammar_words,
        "grammar_every_n_steps": args.grammar_every_n_steps,
        "seed": args.seed,
        "aux_mode": args.aux_mode,
        "unary_mode": args.unary_mode,
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(full_config, f, indent=2)

    # ---- Load Data ----
    texts = load_childes_data(data_path)
    split_idx = int(len(texts) * config.train_split)
    train_texts = texts[:split_idx]
    val_texts = texts[split_idx:]
    print(f"Train: {len(train_texts):,} | Val: {len(val_texts):,}")

    # ---- Tokenizer ----
    if args.baseline_tokenizer:
        tokenizer_path = Path(args.baseline_tokenizer)
        print(f"\nLoading pre-trained tokenizer from {tokenizer_path}")
    else:
        tokenizer_dir = output_dir / "tokenizer"
        tokenizer_path = Path(train_tokenizer(train_texts, config.vocab_size, tokenizer_dir))

    tokenizer = RobertaTokenizerFast(
        tokenizer_file=f"{tokenizer_path}/tokenizer.json",
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    print(f"Tokenizer vocab size: {len(tokenizer)}")

    # ---- Datasets ----
    print("\nCreating training dataset...")
    train_dataset = CHILDESDataset(train_texts, tokenizer, config.max_seq_length)

    print("Creating validation dataset...")
    val_dataset = CHILDESDataset(val_texts, tokenizer, config.max_seq_length)

    collator = MLMCollator(tokenizer, config.mlm_probability)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
        pin_memory=True if device.type == "cuda" else False,
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=True if device.type == "cuda" else False,
    )

    # ---- Model ----
    model = create_model(config, len(tokenizer))

    # ---- Logging ----
    use_wandb = args.wandb and WANDB_AVAILABLE
    use_tensorboard = args.tensorboard and TENSORBOARD_AVAILABLE

    if use_wandb:
        wandb.init(
            project="owcd",
            name=f"constrained-lam{args.lambda_constraint}-phase{args.grammar_phase}-seed{args.seed}",
            config=full_config,
        )

    # ---- Estimate timing ----
    baseline_sps = 21.0  # steps/s from your baseline runs
    grammar_sps = 1.2    # steps/s from integration test
    n = args.grammar_every_n_steps
    est_sps = 1.0 / ((n - 1) / (n * baseline_sps) + 1.0 / (n * grammar_sps))
    est_hours = args.max_steps / est_sps / 3600
    print(f"\n  Estimated speed: ~{est_sps:.1f} steps/s")
    print(f"  Estimated time: ~{est_hours:.1f} hours for {args.max_steps:,} steps")

    # ---- Create Constrained Trainer ----
    trainer = ConstrainedTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        device=device,
        output_dir=output_dir,
        grammar=grammar,
        lexicon=lexicon,
        lambda_constraint=args.lambda_constraint,
        grammar_sample_ratio=args.grammar_sample_ratio,
        max_grammar_words=args.max_grammar_words,
        grammar_every_n_steps=args.grammar_every_n_steps,
        use_wandb=use_wandb,
        use_tensorboard=use_tensorboard,
        seed=args.seed,
        aux_mode=args.aux_mode,
        unary_mode=args.unary_mode,
    )

    # ---- Train ----
    train_losses = trainer.train()

    # ---- Save logs ----
    with open(output_dir / "training_log.json", "w") as f:
        json.dump({
            "train_losses": train_losses,
            "mlm_losses": trainer.mlm_losses,
            "grammar_losses": trainer.grammar_losses,
            "final_step": trainer.global_step,
            "best_val_loss": trainer.best_val_loss,
            "lambda_constraint": args.lambda_constraint,
            "grammar_phase": args.grammar_phase,
            "grammar_every_n_steps": args.grammar_every_n_steps,
        }, f, indent=2)

    if use_wandb:
        wandb.finish()

    print(f"\nConstrained training complete! Output: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
