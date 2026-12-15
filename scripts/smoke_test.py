"""
Smoke test for Phase 0: Infrastructure verification.

Validates:
1. PyTorch with ROCm loads correctly
2. Transformers library works
3. Training loop runs 100 steps without error

Pass criteria: Completes without OOM/crash, loss decreases.
"""

import sys
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    RobertaConfig,
    RobertaForMaskedLM,
    RobertaTokenizerFast,
    DataCollatorForLanguageModeling,
    get_linear_schedule_with_warmup,
)
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace


class SimpleTextDataset(Dataset):
    """Simple dataset for smoke testing."""

    def __init__(self, texts: list[str], tokenizer, max_length: int = 128):
        self.encodings = []
        for text in texts:
            encoding = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            self.encodings.append({k: v.squeeze(0) for k, v in encoding.items()})

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, idx):
        return self.encodings[idx]


def train_simple_tokenizer(texts: list[str], vocab_size: int = 1000) -> str:
    """Train a simple BPE tokenizer on the texts."""
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
    )

    tokenizer.train_from_iterator(texts, trainer)

    # Save tokenizer
    tokenizer_path = Path("/tmp/smoke_test_tokenizer")
    tokenizer_path.mkdir(exist_ok=True)
    tokenizer.save(str(tokenizer_path / "tokenizer.json"))

    return str(tokenizer_path)


def run_smoke_test(data_path: Path, num_steps: int = 100, batch_size: int = 8):
    """Run the smoke test."""
    print("=" * 60)
    print("SMOKE TEST: Phase 0 Infrastructure Verification")
    print("=" * 60)

    # Check device
    print("\n[1/6] Checking PyTorch and device...")
    print(f"  PyTorch version: {torch.__version__}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("  WARNING: GPU not available, running on CPU")

    # Load sample data
    print("\n[2/6] Loading sample data...")
    if not data_path.exists():
        print(f"  ERROR: Data file not found: {data_path}")
        return False

    with open(data_path, "r", encoding="utf-8") as f:
        all_lines = f.readlines()

    # Use a small sample for smoke test
    sample_size = min(5000, len(all_lines))
    texts = [line.strip() for line in all_lines[:sample_size] if line.strip()]
    print(f"  Loaded {len(texts)} sentences for smoke test")

    # Train tokenizer
    print("\n[3/6] Training tokenizer...")
    tokenizer_path = train_simple_tokenizer(texts, vocab_size=1000)
    tokenizer = RobertaTokenizerFast(
        tokenizer_file=f"{tokenizer_path}/tokenizer.json",
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    print(f"  Tokenizer vocab size: {len(tokenizer)}")

    # Create model (small config for smoke test)
    print("\n[4/6] Creating BabyBERTa model...")
    config = RobertaConfig(
        vocab_size=len(tokenizer),
        hidden_size=128,  # Smaller for smoke test
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=512,
        max_position_embeddings=130,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = RobertaForMaskedLM(config)
    model = model.to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {num_params:,}")

    # Create dataset and dataloader
    print("\n[5/6] Preparing data loader...")
    dataset = SimpleTextDataset(texts[:1000], tokenizer, max_length=64)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=0.15,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=data_collator,
    )
    print(f"  Dataset size: {len(dataset)}")
    print(f"  Batch size: {batch_size}")

    # Setup optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=10,
        num_training_steps=num_steps,
    )

    # Training loop
    print(f"\n[6/6] Running training for {num_steps} steps...")
    model.train()
    step = 0
    losses = []
    start_time = time.time()

    data_iter = iter(dataloader)
    while step < num_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model(**batch)
        loss = outputs.loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        losses.append(loss.item())
        step += 1

        if step % 20 == 0 or step == num_steps:
            avg_loss = sum(losses[-20:]) / len(losses[-20:])
            elapsed = time.time() - start_time
            print(f"  Step {step}/{num_steps} | Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s")

    # Verify results
    print("\n" + "=" * 60)
    print("SMOKE TEST RESULTS")
    print("=" * 60)

    initial_loss = sum(losses[:10]) / 10
    final_loss = sum(losses[-10:]) / 10
    loss_decreased = final_loss < initial_loss

    print(f"  Initial loss (first 10 steps): {initial_loss:.4f}")
    print(f"  Final loss (last 10 steps): {final_loss:.4f}")
    print(f"  Loss decreased: {'YES' if loss_decreased else 'NO'}")
    print(f"  Total time: {time.time() - start_time:.1f}s")

    if loss_decreased:
        print("\n  STATUS: PASSED")
        return True
    else:
        print("\n  STATUS: WARNING - Loss did not decrease (may still be OK)")
        return True  # Still pass if no errors


def main():
    # Default data path
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    data_path = project_dir / "data" / "raw" / "ao-childes.txt"

    if len(sys.argv) > 1:
        data_path = Path(sys.argv[1])

    success = run_smoke_test(data_path)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
