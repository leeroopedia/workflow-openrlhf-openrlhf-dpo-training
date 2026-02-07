"""
Data loading utilities for DPO training.

Handles loading, blending, and splitting of preference datasets
from various sources (HuggingFace Hub, local files, disk).
"""

import logging
import os
from typing import Optional

from datasets import concatenate_datasets, interleave_datasets, load_dataset, load_from_disk

logger = logging.getLogger(__name__)


def blending_datasets(
    datasets: str,
    probabilities: Optional[str] = None,
    strategy=None,
    seed: int = 42,
    max_count: int = int(1e8),
    stopping_strategy: str = "all_exhausted",
    dataset_split: str = "train",
):
    """Load and optionally blend multiple datasets.

    Supports loading from:
    - HuggingFace Hub (e.g., 'username/dataset_name')
    - Local files (.json, .jsonl, .csv, .parquet)
    - Local directories saved with datasets.save_to_disk()

    Multiple datasets can be comma-separated and optionally blended
    with probability sampling.

    Args:
        datasets: Comma-separated list of dataset paths.
        probabilities: Comma-separated sampling probabilities (one per dataset).
            If None, datasets are concatenated directly.
        strategy: Training strategy object (for logging).
        seed: Random seed for reproducibility.
        max_count: Maximum samples per dataset.
        stopping_strategy: Strategy for interleaved datasets ('all_exhausted'
            or 'first_exhausted').
        dataset_split: Which split to load ('train', 'test', etc.).

    Returns:
        A HuggingFace Dataset object containing the blended data.
    """
    dataset_list = [d.strip() for d in datasets.split(",")]
    prob_list = None
    if probabilities is not None:
        prob_list = list(map(float, probabilities.split(",")))
        assert len(prob_list) == len(dataset_list), (
            f"Number of probabilities ({len(prob_list)}) must match "
            f"number of datasets ({len(dataset_list)})"
        )

    data_list = []
    for dataset_path in dataset_list:
        _log = strategy.print if strategy else logger.info

        # Handle @data_dir syntax
        data_dir = None
        if "@" in dataset_path:
            dataset_path, data_dir = dataset_path.split("@")
            dataset_path = dataset_path.strip()
            data_dir = data_dir.strip()

        ext = os.path.splitext(dataset_path)[-1].lower()

        if ext in (".json", ".jsonl", ".csv", ".parquet", ".arrow"):
            file_ext = ext.strip(".").replace("jsonl", "json")
            data = load_dataset(file_ext, data_files=dataset_path)
            _log(f"Loaded {dataset_path} from local file")
        elif os.path.isdir(dataset_path):
            try:
                data = load_from_disk(dataset_path)
                _log(f"Loaded {dataset_path} from disk")
            except Exception:
                data = load_dataset(dataset_path, data_dir=data_dir)
                _log(f"Loaded {dataset_path} from directory")
        else:
            data = load_dataset(dataset_path, data_dir=data_dir)
            _log(f"Loaded {dataset_path} from hub/files")

        if dataset_split and dataset_split in data:
            data = data[dataset_split]
        data = data.select(range(min(max_count, len(data))))
        data_list.append(data)

    if prob_list is None:
        result = concatenate_datasets(data_list)
    else:
        result = interleave_datasets(
            data_list,
            probabilities=prob_list,
            seed=seed,
            stopping_strategy=stopping_strategy,
        )

    logger.info("Blended dataset: %d total samples", len(result))
    return result


def load_preference_data(
    dataset_path: str,
    tokenizer,
    max_length: int,
    strategy=None,
    input_template: Optional[str] = None,
    dataset_probs: Optional[str] = None,
    seed: int = 42,
    max_samples: int = int(1e6),
    dataset_split: str = "train",
    eval_dataset_path: Optional[str] = None,
    eval_split: str = "test",
):
    """High-level function to load train (and optionally eval) preference datasets.

    Args:
        dataset_path: Comma-separated dataset path(s).
        tokenizer: Tokenizer for encoding text.
        max_length: Maximum sequence length.
        strategy: Training strategy object.
        input_template: Optional prompt template.
        dataset_probs: Sampling probabilities for multiple datasets.
        seed: Random seed.
        max_samples: Maximum number of samples.
        dataset_split: Training split name.
        eval_dataset_path: Optional evaluation dataset path.
        eval_split: Evaluation split name.

    Returns:
        Tuple of (train_dataset, eval_dataset). eval_dataset may be None.
    """
    from src.data.dataset import PreferenceDataset

    # Load training data
    train_data = blending_datasets(
        dataset_path,
        probabilities=dataset_probs,
        strategy=strategy,
        seed=seed,
        max_count=max_samples,
        dataset_split=dataset_split,
    )
    train_data = train_data.select(range(min(max_samples, len(train_data))))
    train_dataset = PreferenceDataset(
        train_data,
        tokenizer,
        max_length,
        strategy,
        input_template=input_template,
        is_dpo=True,
    )

    # Optionally load evaluation data
    eval_dataset = None
    if eval_dataset_path:
        eval_data = blending_datasets(
            eval_dataset_path,
            strategy=strategy,
            dataset_split=eval_split,
        )
        eval_dataset = PreferenceDataset(
            eval_data,
            tokenizer,
            max_length,
            strategy,
            input_template=input_template,
            is_dpo=True,
        )

    return train_dataset, eval_dataset
