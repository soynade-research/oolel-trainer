# Oolel-trainer

This repository contains the training pipeline for Oolel-small, a family of Wolof language models designed for on-device usage and deployment.

Part of the Oolel family, this model is designed for high efficiency on resource-constrained devices. It is trained on a mix of open-source data and high-quality synthetic data distilled from our larger Oolel-7B models using our open-source [Oolel-translator](https://github.com/soynade-research/oolel-translator).

## Requirements

- Python 3.11+
- CUDA-capable GPU
- `uv` package manager

## Installation

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11 && source .venv/bin/activate
uv sync && uv pip install flash-attn==2.8.3 --no-build-isolation
```

## Training

We recommend running inside a tmux session to keep training alive over SSH:

```bash
apt-get update && apt-get install -y tmux
tmux new -s oolel-training
```

Then launch:

```bash
sh train.sh
```

`train.sh` is an example invocation. Pass the following arguments to
`python -m src.train` to configure training.

Use `--gradient_checkpointing` to enable checkpointing and
`--no-gradient_checkpointing` to disable it (the default). Do not pass a
`True` or `False` string.

## Arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `--model_name_or_path` | required | Model identifier or local path |
| `--dataset_name` | required | Training dataset identifier |
| `--output_dir` | `./oolel-small-finetuned` | Directory for saved weights |
| `--hub_model_id` | `None` | Optional Hub repository |
| `--attn_implementation` | `flash_attention_2` | Attention backend |
| `--max_length` | `4096` | Maximum sequence length |
| `--per_device_train_batch_size` | `2` | Training batch size per device |
| `--per_device_eval_batch_size` | `2` | Evaluation batch size per device |
| `--gradient_accumulation_steps` | `8` | Steps accumulated per update |
| `--gradient_checkpointing, --no-gradient_checkpointing` | `False` | Enable or disable activation checkpointing |
| `--learning_rate` | `2e-05` | Optimizer learning rate |
| `--epochs` | `3` | Number of training epochs |
| `--lr_scheduler_type` | `constant` | Learning-rate schedule |
| `--warmup_ratio` | `0.05` | Fraction of warmup steps |
| `--weight_decay` | `0.01` | Weight decay coefficient |
| `--max_grad_norm` | `1.0` | Gradient clipping norm |
| `--optim` | `adamw_torch_fused` | Optimizer implementation |
| `--logging_steps` | `10` | Steps between log entries |
| `--report_to` | `tensorboard` | Metrics reporting integration |

Attention is set with `--attn_implementation` in `train.sh`: `flash_attention_2` is the default (it needs the `flash-attn` package installed above and a supported GPU); use `eager` instead if your hardware does not support FlashAttention.

## Tests
The unit suite covers deterministic dataset validation and training configuration;
it does not download models or datasets. Run it with:
```bash
uv sync --only-group dev --locked
uv run --no-sync --with pytest-cov==7.1.0 --with coverage==7.14.0 \
  pytest --cov=src.training_config --cov-report=term-missing
```

## Citation

```bibtex
@misc{oolel-small,
  author = {Soynade Research},
  title  = {Oolel-small: Small and frugal Wolof Language Models},
  year   = {2026},
  url    = {https://github.com/soynade-research/oolel-trainer}
}
```
