"""
Preference dataset for DPO training.

Loads and preprocesses paired preference data (chosen/rejected responses)
for Direct Preference Optimization. Handles tokenization, chat template
application, and collation for the training loop.
"""

import logging
from typing import Callable, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


def preprocess_data(
    data: dict,
    input_template: Optional[str] = None,
    prompt_key: Optional[str] = None,
    chosen_key: str = "chosen",
    rejected_key: str = "rejected",
    apply_chat_template: Optional[Callable] = None,
    is_dpo: bool = False,
) -> Tuple[str, str, str, float]:
    """Extract and format prompt, chosen, and rejected text from a data sample.

    Supports two modes:
    1. Chat template mode: Uses the tokenizer's chat template to format
       multi-turn conversations.
    2. Plain text mode: Uses raw text fields with optional input_template
       formatting.

    Args:
        data: A single dataset example dict.
        input_template: Optional template string with '{}' placeholder for the prompt.
        prompt_key: Key for the prompt field. If None, prompt is inferred from
            chosen/rejected.
        chosen_key: Key for the chosen response field.
        rejected_key: Key for the rejected response field.
        apply_chat_template: Callable chat template function from the tokenizer.
        is_dpo: Whether this is for DPO (affects prompt extraction with chat templates).

    Returns:
        Tuple of (prompt, chosen, rejected, margin).
    """
    if apply_chat_template:
        if prompt_key:
            prompt = apply_chat_template(data[prompt_key], tokenize=False, add_generation_prompt=True)
            chosen = apply_chat_template(data[prompt_key] + data[chosen_key], tokenize=False)[len(prompt):]
            rejected = apply_chat_template(data[prompt_key] + data[rejected_key], tokenize=False)[len(prompt):]
        else:
            prompt = ""
            chosen = apply_chat_template(data[chosen_key], tokenize=False)
            rejected = apply_chat_template(data[rejected_key], tokenize=False)

            if is_dpo:
                prompt = apply_chat_template(
                    data[chosen_key][:-1], tokenize=False, add_generation_prompt=True
                )
                chosen = chosen[len(prompt):]
                rejected = rejected[len(prompt):]
    else:
        if prompt_key:
            prompt = data[prompt_key]
            if input_template:
                prompt = input_template.format(prompt)
        else:
            prompt = ""
        chosen = data[chosen_key]
        rejected = data[rejected_key]

    margin = data.get("margin", 0)
    return prompt, chosen, rejected, margin


class PreferenceDataset(Dataset):
    """Dataset for DPO training on preference pairs.

    Processes raw preference data into tokenized chosen/rejected pairs
    suitable for the DPO training loop. Each item returns token IDs
    and attention masks for both chosen and rejected responses, along
    with prompt length information for loss masking.

    Args:
        dataset: HuggingFace dataset containing preference pairs.
        tokenizer: Tokenizer for encoding text.
        max_length: Maximum sequence length for tokenization.
        strategy: Training strategy (provides args and distributed utils).
        input_template: Optional prompt template with '{}' placeholder.
        is_dpo: Whether to use DPO-specific preprocessing (default True).
        num_processors: Number of parallel workers for data processing.
    """

    def __init__(
        self,
        dataset,
        tokenizer: Callable,
        max_length: int,
        strategy=None,
        input_template: Optional[str] = None,
        is_dpo: bool = True,
        num_processors: int = 8,
    ) -> None:
        super().__init__()
        self.is_dpo = is_dpo
        self.tokenizer = tokenizer
        self.strategy = strategy
        self.max_length = max_length
        self.input_template = input_template

        # Resolve column keys from strategy args
        self.prompt_key = getattr(strategy.args, "prompt_key", None) if strategy else None
        self.chosen_key = getattr(strategy.args, "chosen_key", "chosen") if strategy else "chosen"
        self.rejected_key = getattr(strategy.args, "rejected_key", "rejected") if strategy else "rejected"
        self.apply_chat_template_fn = None

        if strategy and getattr(strategy.args, "apply_chat_template", False):
            self.apply_chat_template_fn = tokenizer.apply_chat_template
            tokenizer_chat_template = getattr(strategy.args, "tokenizer_chat_template", None)
            if tokenizer_chat_template:
                tokenizer.chat_template = tokenizer_chat_template

        # Process dataset in parallel
        processed = dataset.map(
            self._process_sample,
            remove_columns=dataset.column_names,
            num_proc=num_processors,
        )
        processed = processed.filter(lambda x: x["prompt"] is not None)

        self.prompts = processed["prompt"]
        self.chosens = processed["chosen"]
        self.rejects = processed["reject"]
        self.extras = processed["extra"]

        logger.info(
            "PreferenceDataset initialized: %d samples (filtered from %d)",
            len(self.prompts), len(dataset),
        )

    def _process_sample(self, data: dict) -> dict:
        """Process a single data sample into the internal format."""
        prompt, chosen, reject, margin = preprocess_data(
            data,
            self.input_template,
            self.prompt_key,
            self.chosen_key,
            self.rejected_key,
            self.apply_chat_template_fn,
            self.is_dpo,
        )

        prompt_ids_len = 0
        if self.is_dpo:
            prompt_token = self.tokenizer(
                prompt,
                max_length=self.max_length,
                padding=False,
                truncation=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            prompt_ids_len = prompt_token["attention_mask"].int().sum().item()

            # Filter samples where the prompt alone exceeds max_length
            if prompt_ids_len >= self.max_length - 2:
                prompt = None

        return {
            "prompt": prompt,
            "chosen": chosen,
            "reject": reject,
            "extra": prompt_ids_len if self.is_dpo else margin,
        }

    def __len__(self) -> int:
        return len(self.chosens)

    def __getitem__(self, idx: int):
        prompt = self.prompts[idx]
        chosen = self.chosens[idx]
        reject = self.rejects[idx]
        extra = self.extras[idx]

        # Tokenize chosen response
        chosen_text = (prompt + chosen).rstrip("\n")
        if not chosen_text.endswith(self.tokenizer.eos_token):
            chosen_text += " " + self.tokenizer.eos_token
        chosen_token = self.tokenizer(
            chosen_text,
            max_length=self.max_length,
            padding=False,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False,
        )

        # Tokenize rejected response
        reject_text = (prompt + reject).rstrip("\n")
        if not reject_text.endswith(self.tokenizer.eos_token):
            reject_text += " " + self.tokenizer.eos_token
        reject_token = self.tokenizer(
            reject_text,
            max_length=self.max_length,
            padding=False,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False,
        )

        # Ensure last token is EOS (avoids truncation removing it)
        chosen_token["input_ids"][0][-1] = self.tokenizer.eos_token_id
        reject_token["input_ids"][0][-1] = self.tokenizer.eos_token_id
        chosen_token["attention_mask"][0][-1] = True
        reject_token["attention_mask"][0][-1] = True

        return (
            chosen_token["input_ids"],
            chosen_token["attention_mask"],
            reject_token["input_ids"],
            reject_token["attention_mask"],
            extra,
        )

    def collate_fn(self, item_list: List) -> Tuple:
        """Collate function for DataLoader.

        Pads sequences in a batch to uniform length. DPO uses right-padding,
        while reward model training uses left-padding.
        """
        from src.utils.helpers import zero_pad_sequences

        chosen_ids, chosen_masks, reject_ids, reject_masks, extras = [], [], [], [], []
        for c_id, c_mask, r_id, r_mask, extra in item_list:
            chosen_ids.append(c_id)
            chosen_masks.append(c_mask)
            reject_ids.append(r_id)
            reject_masks.append(r_mask)
            extras.append(extra)

        padding_side = "right" if self.is_dpo else "left"
        chosen_ids = zero_pad_sequences(chosen_ids, side=padding_side, value=self.tokenizer.pad_token_id)
        chosen_masks = zero_pad_sequences(chosen_masks, side=padding_side)
        reject_ids = zero_pad_sequences(reject_ids, side=padding_side, value=self.tokenizer.pad_token_id)
        reject_masks = zero_pad_sequences(reject_masks, side=padding_side)

        return chosen_ids, chosen_masks, reject_ids, reject_masks, extras
