"""
BabyBERTa Training Script - Phase 1 Baseline Replication

Matches Huebner et al. (2021) specifications:
- 4 layers, 256 hidden, 4 attention heads (~8M params)
- 8000 BPE vocabulary trained on CHILDES
- MLM objective (never predict unmasked tokens)
- Learning rate 1e-4, linear warmup 10%
- ~100k training steps
- Checkpoint every 1000 steps

Usage:
    py -3.12 scripts/train_babyberta.py --seed 42
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    RobertaConfig,
    RobertaForMaskedLM,
    RobertaTokenizerFast,
    get_linear_schedule_with_warmup,
)
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

# Optional imports for logging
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


# ============================================================================
# Configuration
# ============================================================================

class BabyBERTaConfig:
    """Configuration matching Huebner et al. (2021)."""

    # Model architecture
    hidden_size: int = 256
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    intermediate_size: int = 2048  # 8x hidden_size, to reach ~8M params
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 128

    # Tokenizer
    vocab_size: int = 8000

    # Training
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0

    # Schedule
    max_steps: int = 100000
    warmup_ratio: float = 0.10  # 10% warmup

    # Batching
    batch_size: int = 32
    gradient_accumulation_steps: int = 1

    # MLM
    mlm_probability: float = 0.15

    # Checkpointing
    save_steps: int = 1000
    eval_steps: int = 1000
    logging_steps: int = 100

    # Data
    max_seq_length: int = 128
    train_split: float = 0.95
    val_split: float = 0.05

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)

    @property
    def warmup_steps(self) -> int:
        return int(self.max_steps * self.warmup_ratio)

    def to_dict(self) -> dict:
        """Convert config to dictionary, excluding properties and methods."""
        result = {}
        for k in dir(self):
            if k.startswith('_'):
                continue
            v = getattr(self, k)
            if callable(v) and not isinstance(v, property):
                continue
            # Skip class-level property descriptors
            if isinstance(getattr(type(self), k, None), property):
                continue
            if isinstance(v, (int, float, str, bool)):
                result[k] = v
        # Add computed warmup_steps
        result['warmup_steps'] = self.warmup_steps
        return result


# ============================================================================
# Data
# ============================================================================

def load_childes_data(data_path: Path) -> list[str]:
    """Load CHILDES data from file."""
    print(f"Loading data from {data_path}...")
    with open(data_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    print(f"  Loaded {len(lines):,} sentences")
    return lines


def train_tokenizer(
    texts: list[str],
    vocab_size: int,
    save_path: Path
) -> str:
    """Train BPE tokenizer on texts."""
    print(f"Training BPE tokenizer with vocab_size={vocab_size}...")

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
        show_progress=True,
    )

    tokenizer.train_from_iterator(texts, trainer)

    # Add post-processor for CLS/SEP tokens
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[
            ("[CLS]", tokenizer.token_to_id("[CLS]")),
            ("[SEP]", tokenizer.token_to_id("[SEP]")),
        ],
    )

    # Save tokenizer
    save_path.mkdir(parents=True, exist_ok=True)
    tokenizer_file = save_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_file))

    print(f"  Saved tokenizer to {tokenizer_file}")
    return str(save_path)


class CHILDESDataset(Dataset):
    """Dataset for CHILDES utterances with MLM."""

    def __init__(
        self,
        texts: list[str],
        tokenizer: RobertaTokenizerFast,
        max_length: int = 128,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Pre-tokenize all texts
        print(f"  Tokenizing {len(texts):,} sentences...")
        self.encodings = []
        for i, text in enumerate(texts):
            encoding = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            self.encodings.append({
                'input_ids': encoding['input_ids'].squeeze(0),
                'attention_mask': encoding['attention_mask'].squeeze(0),
            })
            if (i + 1) % 100000 == 0:
                print(f"    Processed {i + 1:,} sentences...")

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> dict:
        return self.encodings[idx]


class MLMCollator:
    """
    Data collator for MLM that never predicts unmasked tokens.

    Key difference from HuggingFace's DataCollatorForLanguageModeling:
    We set labels to -100 for ALL non-masked positions, ensuring the model
    only learns to predict masked tokens (as per BabyBERTa paper).
    """

    def __init__(
        self,
        tokenizer: RobertaTokenizerFast,
        mlm_probability: float = 0.15,
    ):
        self.tokenizer = tokenizer
        self.mlm_probability = mlm_probability
        self.mask_token_id = tokenizer.mask_token_id
        self.pad_token_id = tokenizer.pad_token_id
        self.special_token_ids = {
            tokenizer.cls_token_id,
            tokenizer.sep_token_id,
            tokenizer.pad_token_id,
        }

    def __call__(self, batch: list[dict]) -> dict:
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])

        # Create labels - start with -100 (ignore index)
        labels = torch.full_like(input_ids, -100)

        # Create probability matrix for masking
        probability_matrix = torch.full(input_ids.shape, self.mlm_probability)

        # Don't mask special tokens
        for special_id in self.special_token_ids:
            if special_id is not None:
                probability_matrix.masked_fill_(input_ids == special_id, 0.0)

        # Don't mask padding
        probability_matrix.masked_fill_(attention_mask == 0, 0.0)

        # Sample masks
        masked_indices = torch.bernoulli(probability_matrix).bool()

        # Set labels ONLY for masked positions (never predict unmasked tokens)
        labels[masked_indices] = input_ids[masked_indices]

        # 80% MASK, 10% random, 10% unchanged
        indices_replaced = torch.bernoulli(
            torch.full(input_ids.shape, 0.8)
        ).bool() & masked_indices
        input_ids[indices_replaced] = self.mask_token_id

        indices_random = torch.bernoulli(
            torch.full(input_ids.shape, 0.5)
        ).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(
            len(self.tokenizer), input_ids.shape, dtype=torch.long
        )
        input_ids[indices_random] = random_words[indices_random]

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
        }


# ============================================================================
# Model
# ============================================================================

def create_model(config: BabyBERTaConfig, vocab_size: int) -> RobertaForMaskedLM:
    """Create BabyBERTa model (RoBERTa with small config)."""
    print("Creating BabyBERTa model...")

    model_config = RobertaConfig(
        vocab_size=vocab_size,
        hidden_size=config.hidden_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        intermediate_size=config.intermediate_size,
        hidden_dropout_prob=config.hidden_dropout_prob,
        attention_probs_dropout_prob=config.attention_probs_dropout_prob,
        max_position_embeddings=config.max_position_embeddings + 2,  # +2 for CLS/SEP
        pad_token_id=0,  # [PAD] is token 0
    )

    model = RobertaForMaskedLM(model_config)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {num_params:,} (~{num_params/1e6:.1f}M)")

    return model


# ============================================================================
# Training
# ============================================================================

class Trainer:
    """Training loop with logging and checkpointing."""

    def __init__(
        self,
        model: RobertaForMaskedLM,
        tokenizer: RobertaTokenizerFast,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader],
        config: BabyBERTaConfig,
        device: torch.device,
        output_dir: Path,
        use_wandb: bool = False,
        use_tensorboard: bool = False,
        seed: int = 42,
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config
        self.device = device
        self.output_dir = output_dir
        self.seed = seed

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            betas=(config.adam_beta1, config.adam_beta2),
            eps=config.adam_epsilon,
            weight_decay=config.weight_decay,
        )

        # Scheduler
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=config.max_steps,
        )

        # Logging
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        self.use_tensorboard = use_tensorboard and TENSORBOARD_AVAILABLE

        if self.use_tensorboard:
            self.tb_writer = SummaryWriter(log_dir=output_dir / "tensorboard")

        # State
        self.global_step = 0
        self.train_losses = []
        self.best_val_loss = float('inf')

    def train(self):
        """Run training loop."""
        print(f"\nStarting training for {self.config.max_steps:,} steps...")
        print(f"  Warmup steps: {self.config.warmup_steps:,}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Learning rate: {self.config.learning_rate}")

        self.model.train()
        data_iter = iter(self.train_dataloader)

        start_time = time.time()
        running_loss = 0.0
        num_samples = 0

        while self.global_step < self.config.max_steps:
            # Get next batch
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_dataloader)
                batch = next(data_iter)

            # Forward pass
            batch = {k: v.to(self.device) for k, v in batch.items()}
            outputs = self.model(**batch)
            loss = outputs.loss

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_grad_norm
            )

            # Optimizer step
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

            # Track loss
            running_loss += loss.item()
            num_samples += 1
            self.global_step += 1

            # Logging
            if self.global_step % self.config.logging_steps == 0:
                avg_loss = running_loss / num_samples
                elapsed = time.time() - start_time
                steps_per_sec = self.global_step / elapsed
                lr = self.scheduler.get_last_lr()[0]

                print(f"Step {self.global_step:>6} | "
                      f"Loss: {avg_loss:.4f} | "
                      f"LR: {lr:.2e} | "
                      f"Speed: {steps_per_sec:.1f} steps/s")

                if self.use_wandb:
                    wandb.log({
                        "train/loss": avg_loss,
                        "train/learning_rate": lr,
                        "train/steps_per_second": steps_per_sec,
                    }, step=self.global_step)

                if self.use_tensorboard:
                    self.tb_writer.add_scalar("train/loss", avg_loss, self.global_step)
                    self.tb_writer.add_scalar("train/learning_rate", lr, self.global_step)

                self.train_losses.append(avg_loss)
                running_loss = 0.0
                num_samples = 0

            # Evaluation
            if self.global_step % self.config.eval_steps == 0:
                val_loss = self.evaluate()
                if self.use_wandb:
                    wandb.log({"val/loss": val_loss}, step=self.global_step)
                if self.use_tensorboard:
                    self.tb_writer.add_scalar("val/loss", val_loss, self.global_step)
                self.model.train()

            # Checkpointing
            if self.global_step % self.config.save_steps == 0:
                self.save_checkpoint()

        # Final save
        self.save_checkpoint(final=True)

        total_time = time.time() - start_time
        print(f"\nTraining complete in {total_time/3600:.2f} hours")

        return self.train_losses

    def evaluate(self) -> float:
        """Run evaluation on validation set."""
        if self.val_dataloader is None:
            return 0.0

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                total_loss += outputs.loss.item()
                num_batches += 1

                # Limit eval batches for speed
                if num_batches >= 100:
                    break

        avg_loss = total_loss / max(num_batches, 1)
        print(f"  Validation loss: {avg_loss:.4f}")

        if avg_loss < self.best_val_loss:
            self.best_val_loss = avg_loss
            self.save_checkpoint(best=True)

        return avg_loss

    def save_checkpoint(self, best: bool = False, final: bool = False):
        """Save model checkpoint."""
        if best:
            save_dir = self.output_dir / "best_model"
        elif final:
            save_dir = self.output_dir / "final_model"
        else:
            save_dir = self.output_dir / f"checkpoint-{self.global_step}"

        save_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)

        # Save training state
        state = {
            'global_step': self.global_step,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'best_val_loss': self.best_val_loss,
            'config': self.config.to_dict(),
            'seed': self.seed,
        }
        torch.save(state, save_dir / "training_state.pt")

        tag = "[BEST]" if best else "[FINAL]" if final else ""
        print(f"  Saved checkpoint {tag}: {save_dir}")


# ============================================================================
# Main
# ============================================================================

def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train BabyBERTa model")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--data-path", type=str, default=None,
                        help="Path to CHILDES data file")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for checkpoints")
    parser.add_argument("--max-steps", type=int, default=100000,
                        help="Maximum training steps")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Training batch size")
    parser.add_argument("--wandb", action="store_true",
                        help="Enable Weights & Biases logging")
    parser.add_argument("--tensorboard", action="store_true",
                        help="Enable TensorBoard logging")
    parser.add_argument("--no-wandb", action="store_true",
                        help="Disable Weights & Biases logging")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--baseline-tokenizer", type=str, default=None,
                        help="Path to pre-trained tokenizer dir (skip training new one)")
    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)
    print(f"Random seed: {args.seed}")

    # Paths
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent

    data_path = Path(args.data_path) if args.data_path else \
                project_dir / "data" / "raw" / "ao-childes.txt"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else \
                 project_dir / "results" / "checkpoints" / f"babyberta_seed{args.seed}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Data path: {data_path}")
    print(f"Output directory: {output_dir}")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Config
    config = BabyBERTaConfig(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
    )

    # Save config
    with open(output_dir / "config.json", 'w') as f:
        json.dump(config.to_dict(), f, indent=2)

    # Load data
    texts = load_childes_data(data_path)

    # Split data
    split_idx = int(len(texts) * config.train_split)
    train_texts = texts[:split_idx]
    val_texts = texts[split_idx:]
    print(f"Train: {len(train_texts):,} | Val: {len(val_texts):,}")

    # Train or load tokenizer
    if args.baseline_tokenizer:
        tokenizer_path = Path(args.baseline_tokenizer)
        print(f"\nUsing pre-trained tokenizer from {tokenizer_path}")
    else:
        tokenizer_dir = output_dir / "tokenizer"
        tokenizer_path = train_tokenizer(train_texts, config.vocab_size, tokenizer_dir)

    tokenizer = RobertaTokenizerFast(
        tokenizer_file=f"{tokenizer_path}/tokenizer.json",
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    print(f"Tokenizer vocab size: {len(tokenizer)}")

    # Create datasets
    print("\nCreating training dataset...")
    train_dataset = CHILDESDataset(train_texts, tokenizer, config.max_seq_length)

    print("Creating validation dataset...")
    val_dataset = CHILDESDataset(val_texts, tokenizer, config.max_seq_length)

    # Create data loaders
    collator = MLMCollator(tokenizer, config.mlm_probability)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,  # Windows compatibility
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

    # Create model
    model = create_model(config, len(tokenizer))

    # Initialize logging
    use_wandb = args.wandb and not args.no_wandb and WANDB_AVAILABLE
    use_tensorboard = args.tensorboard and TENSORBOARD_AVAILABLE

    if use_wandb:
        wandb.init(
            project="owcd",
            name=f"babyberta-seed{args.seed}",
            config={
                **config.to_dict(),
                "seed": args.seed,
                "num_train_samples": len(train_dataset),
                "num_val_samples": len(val_dataset),
            }
        )

    # Create trainer
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        device=device,
        output_dir=output_dir,
        use_wandb=use_wandb,
        use_tensorboard=use_tensorboard,
        seed=args.seed,
    )

    # Train
    train_losses = trainer.train()

    # Save final training log
    with open(output_dir / "training_log.json", 'w') as f:
        json.dump({
            "train_losses": train_losses,
            "final_step": trainer.global_step,
            "best_val_loss": trainer.best_val_loss,
        }, f, indent=2)

    if use_wandb:
        wandb.finish()

    print(f"\nTraining complete! Checkpoints saved to: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
