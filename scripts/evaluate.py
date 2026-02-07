#!/usr/bin/env python3
"""
Evaluate a DPO-aligned model on a preference dataset.

Measures alignment quality by computing preference accuracy (how often
the model assigns higher probability to the chosen response vs rejected)
and the average DPO loss on an evaluation set.

Usage:
    python scripts/evaluate.py \\
        --model_path ./checkpoints/dpo \\
        --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \\
        --dataset_split test \\
        --max_len 8192

    python scripts/evaluate.py --help
"""

import argparse
import logging
from typing import List, Tuple

import torch
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a DPO-trained model on preference data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model_path", type=str, required=True,
                         help="Path to the trained DPO model")
    parser.add_argument("--ref_model_path", type=str, default=None,
                         help="Path to the reference model (defaults to --model_path)")
    parser.add_argument("--dataset", type=str, required=True,
                         help="Evaluation dataset path")
    parser.add_argument("--dataset_split", type=str, default="test",
                         help="Dataset split to evaluate on")
    parser.add_argument("--max_len", type=int, default=8192,
                         help="Maximum sequence length")
    parser.add_argument("--batch_size", type=int, default=4,
                         help="Evaluation batch size")
    parser.add_argument("--beta", type=float, default=0.1,
                         help="DPO beta (must match training)")
    parser.add_argument("--param_dtype", type=str, default="bf16",
                         choices=["bf16", "fp16"],
                         help="Model precision")
    parser.add_argument("--chosen_key", type=str, default="chosen")
    parser.add_argument("--rejected_key", type=str, default="rejected")
    parser.add_argument("--apply_chat_template", action="store_true", default=False)
    return parser.parse_args()


def compute_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lengths: List[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-example sum and mean log-probs for response tokens."""
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, :-1, :]
        labels = input_ids[:, 1:]
        log_probs = torch.log_softmax(logits, dim=-1)
        per_token = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

    # Mask out prompt tokens
    loss_mask = attention_mask.clone().bool()
    for mask, plen in zip(loss_mask, prompt_lengths):
        mask[:plen] = False
    loss_mask = loss_mask[:, 1:]

    sums = (per_token * loss_mask).sum(-1)
    means = (per_token * loss_mask).sum(-1) / loss_mask.sum(-1).clamp(min=1)
    return sums, means


def main():
    args = parse_args()

    if args.ref_model_path is None:
        args.ref_model_path = args.model_path

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.models.loss import DPOLoss
    from src.utils.helpers import convert_to_torch_dtype

    torch_dtype = convert_to_torch_dtype(args.param_dtype)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("Loading policy model from %s", args.model_path)
    policy = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch_dtype, trust_remote_code=True,
    ).to(device).eval()

    logger.info("Loading reference model from %s", args.ref_model_path)
    ref = AutoModelForCausalLM.from_pretrained(
        args.ref_model_path, torch_dtype=torch_dtype, trust_remote_code=True,
    ).to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Loading evaluation dataset: %s (split=%s)", args.dataset, args.dataset_split)
    from datasets import load_dataset
    dataset = load_dataset(args.dataset, split=args.dataset_split)

    loss_fn = DPOLoss(beta=args.beta)

    total_acc = 0.0
    total_loss = 0.0
    count = 0

    logger.info("Running evaluation...")
    for i in tqdm(range(0, len(dataset), args.batch_size), desc="Evaluating"):
        batch = dataset[i:i + args.batch_size]
        chosen_texts = batch[args.chosen_key]
        rejected_texts = batch[args.rejected_key]

        # Simple tokenization (no chat template for evaluation simplicity)
        chosen_enc = tokenizer(
            chosen_texts, padding=True, truncation=True,
            max_length=args.max_len, return_tensors="pt",
        ).to(device)
        rejected_enc = tokenizer(
            rejected_texts, padding=True, truncation=True,
            max_length=args.max_len, return_tensors="pt",
        ).to(device)

        prompt_lens = [0] * len(chosen_texts)  # simplified: no prompt masking

        c_logps, _ = compute_logprobs(policy, chosen_enc.input_ids, chosen_enc.attention_mask, prompt_lens)
        r_logps, _ = compute_logprobs(policy, rejected_enc.input_ids, rejected_enc.attention_mask, prompt_lens)
        ref_c_logps, _ = compute_logprobs(ref, chosen_enc.input_ids, chosen_enc.attention_mask, prompt_lens)
        ref_r_logps, _ = compute_logprobs(ref, rejected_enc.input_ids, rejected_enc.attention_mask, prompt_lens)

        loss, chosen_reward, rejected_reward = loss_fn(c_logps, r_logps, ref_c_logps, ref_r_logps)

        acc = (chosen_reward > rejected_reward).float().mean().item()
        total_acc += acc * len(chosen_texts)
        total_loss += loss.item() * len(chosen_texts)
        count += len(chosen_texts)

    avg_acc = total_acc / max(count, 1)
    avg_loss = total_loss / max(count, 1)

    logger.info("=" * 50)
    logger.info("Evaluation Results:")
    logger.info("  Samples:            %d", count)
    logger.info("  Preference Accuracy: %.4f (%.1f%%)", avg_acc, avg_acc * 100)
    logger.info("  Average DPO Loss:    %.4f", avg_loss)
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
