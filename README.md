# OpenRLHF DPO Training

> Align language models to human preferences using Direct Preference Optimization -- no reward model required.

## Overview

### What is this?

This workflow trains a language model to prefer "good" responses over "bad" ones, using pairs of human-rated examples. Unlike traditional RLHF (which needs a separate reward model and complex PPO training), DPO directly optimizes the model on preference data in a single supervised-learning-style step.

### Why use this?

Training with human feedback typically involves a multi-stage pipeline: first train a reward model, then run PPO to optimize against it. DPO simplifies this to a single training stage that is easier to implement, more stable to train, and requires less compute. You get aligned model outputs with significantly less infrastructure.

### When to use this?

Use DPO when you:
- Have a dataset of human preference pairs (chosen vs. rejected responses)
- Want to align a model without building a reward model
- Need a stable, reproducible training process
- Are working with a fixed offline preference dataset

**Example use cases:**
- Aligning an SFT-trained chatbot to be more helpful and less harmful
- Training a code assistant to prefer correct, safe solutions over flawed ones
- Fine-tuning a model on domain-specific quality preferences

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA 11.8+ with compatible NVIDIA GPUs
- At least 2x A100 80GB (for full Llama-3-8B) or 1x A100 (with LoRA/QLoRA)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openrlhf-openrlhf-dpo-training.git
cd workflow-openrlhf-openrlhf-dpo-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Full fine-tuning with DeepSpeed ZeRO-3
deepspeed --module scripts.train \
    --pretrain OpenRLHF/Llama-3-8b-sft-mixture \
    --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \
    --beta 0.1 \
    --zero_stage 3 \
    --apply_chat_template \
    --gradient_checkpointing

# Memory-efficient LoRA variant
deepspeed --module scripts.train \
    --pretrain OpenRLHF/Llama-3-8b-sft-mixture \
    --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \
    --lora_rank 64 --lora_alpha 128 \
    --zero_stage 2 --ref_offload \
    --apply_chat_template

# Or use the example launch script
bash scripts/run_dpo.sh
```

---

## Project Structure

```
workflow-openrlhf-openrlhf-dpo-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                # Default hyperparameters
│   └── experiments/
│       └── llama3_8b_lora.yaml     # LoRA experiment config
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py              # PreferenceDataset: tokenizes chosen/rejected pairs
│   │   └── loader.py               # Dataset blending and loading from Hub/local
│   ├── models/
│   │   ├── __init__.py
│   │   ├── actor.py                # Actor model wrapper (LoRA, quantization, DeepSpeed)
│   │   └── loss.py                 # DPO, IPO, and cDPO loss functions
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py              # DPO training loop with eval and checkpointing
│   └── utils/
│       ├── __init__.py
│       └── helpers.py              # Config loading, tokenizer setup, padding utils
├── scripts/
│   ├── train.py                    # Main training entry point
│   ├── evaluate.py                 # Evaluate alignment quality on held-out data
│   └── run_dpo.sh                  # Example DeepSpeed launch script
└── tests/
    ├── __init__.py
    └── test_loss.py                # Unit tests for DPO loss
```

**Why this structure?** This is an ML training workflow, so it follows conventions familiar to ML practitioners: `config/` for hyperparameters, `src/` for modular code separated by responsibility (data, models, training), `scripts/` for entry points, and `tests/` for validation. The separation makes it straightforward to swap datasets, modify the loss function, or extend the trainer independently.

---

## Configuration

Training can be configured via command-line arguments or YAML config files. The YAML files in `config/` serve as documented references for all parameters.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--pretrain` | HuggingFace model name or local path for the policy model | *required* |
| `--ref_pretrain` | Reference model path (defaults to `--pretrain`) | `None` |
| `--dataset` | Preference dataset (HuggingFace Hub or local path) | *required* |
| `--beta` | DPO temperature -- controls KL penalty strength | `0.1` |
| `--learning_rate` | Peak learning rate | `5e-7` |
| `--max_epochs` | Number of training epochs | `1` |
| `--max_len` | Maximum sequence length (tokens) | `8192` |
| `--zero_stage` | DeepSpeed ZeRO optimization stage (0-3) | `2` |
| `--lora_rank` | LoRA rank (0 = full fine-tuning) | `0` |
| `--ref_offload` | Offload reference model to CPU | `False` |

---

## Detailed Usage

### Step-by-Step Guide

The DPO training pipeline follows six steps:

1. **Configure distributed strategy** -- Initializes DeepSpeed with ZeRO parallelism for multi-GPU training.

2. **Load policy and reference models** -- Loads two copies of the base model: one trainable (policy), one frozen (reference). Both typically start from the same SFT checkpoint.

3. **Prepare preference dataset** -- Loads chosen/rejected pairs, applies chat templates, tokenizes, and creates dataloaders.

4. **Setup optimizer and scheduler** -- Configures AdamW with cosine LR scheduling and warmup.

5. **Train with DPO objective** -- For each batch, computes log-probabilities under both models and optimizes the policy to prefer chosen over rejected responses relative to the reference baseline.

6. **Save aligned model** -- Saves the trained policy model in HuggingFace format.

### Loss Variants

| Variant | Flag | Description |
|---------|------|-------------|
| Standard DPO | *(default)* | Sigmoid loss on log-ratio differences |
| IPO | `--ipo` | Squared hinge loss for more conservative updates |
| cDPO | `--label_smoothing 0.1` | Label smoothing for robustness to noisy preferences |
| NLL regularization | `--nll_loss_coef 0.1` | Prevents generation quality degradation |

### Memory Optimization

| Technique | When to use |
|-----------|-------------|
| `--zero_stage 3` | Multi-GPU: shards model, optimizer, gradients |
| `--ref_offload` | Moves reference model to CPU, freeing GPU memory |
| `--lora_rank 64` | Trains only LoRA adapters (much less memory) |
| `--load_in_4bit` | QLoRA: 4-bit base model + LoRA (minimal memory) |
| `--gradient_checkpointing` | Trades compute for memory during backprop |
| `--packing_samples` | Packs short sequences to reduce padding waste |

### Evaluation

```bash
python scripts/evaluate.py \
    --model_path ./checkpoints/dpo \
    --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \
    --dataset_split test \
    --beta 0.1
```

This computes preference accuracy (how often the model agrees with human choices) and the average DPO loss on the evaluation set.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Organization

- **One concept per file**: `loss.py` has the loss, `trainer.py` has the training loop, `dataset.py` has data processing.
- **Type hints** on all public function signatures.
- **Docstrings** follow Google style with Args/Returns/Raises sections.

---

## References

- [DPO Paper](https://arxiv.org/abs/2305.18290) -- Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"
- [IPO Paper](https://arxiv.org/abs/2310.12036) -- Azar et al., "A General Theoretical Paradigm to Understand Learning from Human Feedback"
- [cDPO Paper](https://ericmitchell.ai/cdpo.pdf) -- Mitchell, "A Note on DPO with Noisy Preferences & Relationship to IPO"
- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) -- Source framework this workflow is based on
- [DeepSpeed](https://www.deepspeed.ai/) -- Distributed training optimization
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) -- Model and tokenizer infrastructure

---

## License

This project is based on [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF), licensed under the Apache License 2.0.
