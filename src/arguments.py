"""Dependency-free command-line parsing for training."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    """Build the training argument parser without loading model libraries."""
    parser = argparse.ArgumentParser(description="Oolel-small training pipeline")

    # Model & data
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./oolel-small-finetuned")
    parser.add_argument("--hub_model_id", type=str, default=None)
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2")

    # Sequence
    parser.add_argument("--max_length", type=int, default=4096)

    # Batch / accumulation
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument(
        "--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=False
    )

    # Optimisation
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr_scheduler_type", type=str, default="constant")
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--optim", type=str, default="adamw_torch_fused")

    # Logging
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--report_to", type=str, default="tensorboard")

    return parser
