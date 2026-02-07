"""
Utility helpers for DPO training.

Provides configuration loading, tokenizer setup, distributed strategy
initialization, and tensor padding utilities.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file and return a dict.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    logger.info("Loaded config from %s", config_path)
    return config


def convert_to_torch_dtype(param_dtype: str) -> torch.dtype:
    """Convert a string dtype name to the corresponding torch dtype.

    Args:
        param_dtype: One of 'bf16', 'fp16', or 'fp32'.

    Returns:
        Corresponding torch.dtype value.
    """
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    if param_dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype '{param_dtype}'. Choose from: {list(dtype_map.keys())}")
    return dtype_map[param_dtype]


def get_tokenizer(
    pretrain: str,
    model: Any,
    padding_side: str = "right",
    strategy: Any = None,
    use_fast: bool = True,
):
    """Load and configure a tokenizer for the given model.

    Ensures the tokenizer has a pad token and resizes model embeddings
    if necessary.

    Args:
        pretrain: Model name or path to load the tokenizer from.
        model: The model instance (used for embedding resizing).
        padding_side: Which side to pad on ('left' or 'right').
        strategy: Optional training strategy object.
        use_fast: Whether to use the fast tokenizer implementation.

    Returns:
        Configured AutoTokenizer instance.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(pretrain, trust_remote_code=True, use_fast=use_fast)
    tokenizer.padding_side = padding_side

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Resize embeddings if the tokenizer vocabulary is larger than the model's
    if hasattr(model, "resize_token_embeddings"):
        model.resize_token_embeddings(max(tokenizer.vocab_size, model.config.vocab_size))

    if strategy is not None:
        strategy.print(f"Tokenizer loaded: {pretrain}, vocab_size={tokenizer.vocab_size}")

    return tokenizer


def get_strategy(args):
    """Initialize the DeepSpeed distributed training strategy.

    This is a thin wrapper that creates a DeepspeedStrategy from the
    OpenRLHF library, or falls back to a simple namespace if OpenRLHF
    is not installed.

    Args:
        args: Namespace object containing training arguments
            (zero_stage, seed, micro_train_batch_size, train_batch_size, etc.).

    Returns:
        A DeepspeedStrategy instance.
    """
    try:
        from openrlhf.utils import get_strategy as _get_strategy
        return _get_strategy(args)
    except ImportError:
        logger.warning(
            "openrlhf not installed. Install via: pip install openrlhf. "
            "Falling back to basic strategy."
        )
        raise ImportError(
            "OpenRLHF is required for DPO training. "
            "Install it with: pip install openrlhf"
        )


def zero_pad_sequences(
    sequences: List[torch.Tensor],
    side: str = "left",
    value: int = 0,
) -> torch.Tensor:
    """Pad a list of variable-length tensors to the same length.

    Args:
        sequences: List of 2D tensors (batch_size=1, seq_len).
        side: Padding side, either 'left' or 'right'.
        value: Padding value.

    Returns:
        Padded tensor of shape (len(sequences), max_seq_len).
    """
    max_len = max(seq.size(-1) for seq in sequences)
    padded = []
    for seq in sequences:
        pad_len = max_len - seq.size(-1)
        if pad_len == 0:
            padded.append(seq)
        elif side == "left":
            padding = torch.full((*seq.shape[:-1], pad_len), value, dtype=seq.dtype, device=seq.device)
            padded.append(torch.cat([padding, seq], dim=-1))
        else:
            padding = torch.full((*seq.shape[:-1], pad_len), value, dtype=seq.dtype, device=seq.device)
            padded.append(torch.cat([seq, padding], dim=-1))
    return torch.cat(padded, dim=0)
