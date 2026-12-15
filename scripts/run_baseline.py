"""
Run Baseline Experiment - Phase 1

Trains BabyBERTa and evaluates on Zorro in one go.
Target: ~75% Zorro accuracy

Usage:
    py -3.12 scripts/run_baseline.py --seed 42
    py -3.12 scripts/run_baseline.py --seed 42 --quick-test  # For testing (1000 steps)
"""

import argparse
import subprocess
import sys
from pathlib import Path
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(description="Run baseline BabyBERTa experiment")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max-steps", type=int, default=100000,
                        help="Maximum training steps")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Training batch size")
    parser.add_argument("--wandb", action="store_true",
                        help="Enable Weights & Biases logging")
    parser.add_argument("--tensorboard", action="store_true",
                        help="Enable TensorBoard logging")
    parser.add_argument("--quick-test", action="store_true",
                        help="Run quick test with 1000 steps")
    parser.add_argument("--skip-training", action="store_true",
                        help="Skip training, only evaluate")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to model (for --skip-training)")
    args = parser.parse_args()

    script_dir = Path(__file__).parent
    project_dir = script_dir.parent

    # Quick test mode
    if args.quick_test:
        args.max_steps = 1000
        print("Quick test mode: 1000 steps")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = project_dir / "results" / "checkpoints" / f"babyberta_seed{args.seed}_{timestamp}"

    print("=" * 60)
    print("PHASE 1: BASELINE REPLICATION")
    print("=" * 60)
    print(f"Seed: {args.seed}")
    print(f"Max steps: {args.max_steps}")
    print(f"Output: {output_dir}")
    print()

    # Step 1: Training
    if not args.skip_training:
        print("=" * 60)
        print("STEP 1: TRAINING BABYBERTA")
        print("=" * 60)

        train_cmd = [
            sys.executable,  # Use current Python interpreter
            str(script_dir / "train_babyberta.py"),
            "--seed", str(args.seed),
            "--max-steps", str(args.max_steps),
            "--batch-size", str(args.batch_size),
            "--output-dir", str(output_dir),
        ]

        if args.wandb:
            train_cmd.append("--wandb")
        if args.tensorboard:
            train_cmd.append("--tensorboard")

        print(f"Command: {' '.join(train_cmd)}")
        print()

        result = subprocess.run(train_cmd)
        if result.returncode != 0:
            print("Training failed!")
            return 1

        model_path = output_dir / "final_model"
    else:
        if not args.model_path:
            print("ERROR: --model-path required with --skip-training")
            return 1
        model_path = Path(args.model_path)

    # Step 2: Evaluation
    print()
    print("=" * 60)
    print("STEP 2: EVALUATING ON ZORRO")
    print("=" * 60)

    eval_cmd = [
        sys.executable,
        str(script_dir / "evaluate_zorro.py"),
        "--model-path", str(model_path),
        "--output", str(model_path / "zorro_results.json"),
    ]

    print(f"Command: {' '.join(eval_cmd)}")
    print()

    result = subprocess.run(eval_cmd)
    if result.returncode != 0:
        print("Evaluation failed!")
        return 1

    print()
    print("=" * 60)
    print("BASELINE EXPERIMENT COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {model_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
