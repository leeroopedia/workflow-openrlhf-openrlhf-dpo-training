#!/usr/bin/env python3
"""
DPO Training Entry Point.

Trains a language model using Direct Preference Optimization on human
preference data. This script handles argument parsing, model loading,
dataset preparation, and orchestrates the full training loop.

Usage:
    # Full fine-tuning with DeepSpeed
    deepspeed --module scripts.train \\
        --pretrain OpenRLHF/Llama-3-8b-sft-mixture \\
        --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \\
        --beta 0.1 \\
        --zero_stage 3 \\
        --apply_chat_template

    # LoRA fine-tuning (less memory)
    deepspeed --module scripts.train \\
        --pretrain OpenRLHF/Llama-3-8b-sft-mixture \\
        --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \\
        --lora_rank 64 --lora_alpha 128 \\
        --zero_stage 2 --ref_offload

    # Show all options
    python scripts/train.py --help
"""

import argparse
import logging
import math
import os
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for DPO training."""
    parser = argparse.ArgumentParser(
        description="Train a language model with Direct Preference Optimization (DPO).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ---- Checkpointing ----
    ckpt = parser.add_argument_group("Checkpointing")
    ckpt.add_argument("--save_path", type=str, default="./checkpoints/dpo",
                       help="Path to save the final trained model")
    ckpt.add_argument("--save_steps", type=int, default=-1,
                       help="Save checkpoint every N steps (-1 = no intermediate saves)")
    ckpt.add_argument("--save_hf_ckpt", action="store_true", default=False,
                       help="Also save in HuggingFace format at each checkpoint")
    ckpt.add_argument("--disable_ds_ckpt", action="store_true", default=False,
                       help="Skip saving DeepSpeed-format checkpoints")
    ckpt.add_argument("--ckpt_path", type=str, default="./checkpoints/dpo/ds_ckpt",
                       help="Path for DeepSpeed training recovery checkpoints")
    ckpt.add_argument("--max_ckpt_num", type=int, default=3,
                       help="Maximum number of checkpoints to retain")
    ckpt.add_argument("--max_ckpt_mem", type=int, default=int(1e8),
                       help="Maximum memory for checkpoints")
    ckpt.add_argument("--load_checkpoint", action="store_true", default=False,
                       help="Resume training from an existing checkpoint")

    # ---- DeepSpeed / Distributed ----
    ds = parser.add_argument_group("DeepSpeed / Distributed")
    ds.add_argument("--micro_train_batch_size", type=int, default=1,
                     help="Batch size per GPU")
    ds.add_argument("--train_batch_size", type=int, default=256,
                     help="Global training batch size (across all GPUs)")
    ds.add_argument("--max_norm", type=float, default=1.0,
                     help="Maximum gradient norm for clipping")
    ds.add_argument("--gradient_checkpointing", action="store_true", default=False,
                     help="Enable gradient checkpointing for memory savings")
    ds.add_argument("--seed", type=int, default=42,
                     help="Random seed for reproducibility")
    ds.add_argument("--full_determinism", action="store_true", default=False,
                     help="Enable fully reproducible training")
    ds.add_argument("--local_rank", type=int, default=-1,
                     help="Local rank for DeepSpeed (set automatically)")
    ds.add_argument("--zero_stage", type=int, default=2, choices=[0, 1, 2, 3],
                     help="DeepSpeed ZeRO optimization stage")
    ds.add_argument("--param_dtype", type=str, default="bf16", choices=["bf16", "fp16"],
                     help="Model parameter data type")
    ds.add_argument("--ref_offload", action="store_true", default=False,
                     help="Offload reference model to CPU (saves GPU memory)")
    ds.add_argument("--adam_offload", action="store_true", default=False,
                     help="Offload Adam optimizer states to CPU")
    ds.add_argument("--attn_implementation", type=str, default="flash_attention_2",
                     help="Attention backend (flash_attention_2, eager)")
    ds.add_argument("--use_liger_kernel", action="store_true", default=False,
                     help="Enable Liger Kernel optimization")
    ds.add_argument("--overlap_comm", action="store_true", default=False,
                     help="Overlap communication with computation")
    ds.add_argument("--gradient_checkpointing_use_reentrant", action="store_true", default=False)
    ds.add_argument("--disable_fast_tokenizer", action="store_true", default=False)
    ds.add_argument("--zpg", type=int, default=1, help="ZeRO++ max partition size")
    ds.add_argument("--grad_accum_dtype", type=str, default=None)
    ds.add_argument("--deepcompile", action="store_true", default=False)
    ds.add_argument("--ds_tensor_parallel_size", type=int, default=1)

    # ---- DPO Training ----
    dpo = parser.add_argument_group("DPO Training")
    dpo.add_argument("--max_epochs", type=int, default=1,
                      help="Number of training epochs")
    dpo.add_argument("--learning_rate", type=float, default=5e-7,
                      help="Peak learning rate")
    dpo.add_argument("--lr_scheduler", type=str, default="cosine_with_min_lr",
                      help="Learning rate scheduler type")
    dpo.add_argument("--lr_warmup_ratio", type=float, default=0.03,
                      help="Fraction of total steps for LR warmup")
    dpo.add_argument("--min_lr_ratio", type=float, default=0.1,
                      help="Minimum LR as a fraction of peak LR")
    dpo.add_argument("--l2", type=float, default=0.0,
                      help="L2 weight decay coefficient")
    dpo.add_argument("--adam_betas", type=float, nargs=2, default=(0.9, 0.95),
                      help="Adam optimizer beta parameters")
    dpo.add_argument("--beta", type=float, default=0.1,
                      help="DPO regularization coefficient (KL penalty strength)")
    dpo.add_argument("--ipo", action="store_true", default=False,
                      help="Use IPO (Identity Preference Optimization) loss variant")
    dpo.add_argument("--label_smoothing", type=float, default=0.0,
                      help="Label smoothing for cDPO (0 = standard DPO)")
    dpo.add_argument("--nll_loss_coef", type=float, default=0.0,
                      help="NLL regularization loss coefficient")
    dpo.add_argument("--aux_loss_coef", type=float, default=0.0,
                      help="MoE auxiliary balancing loss coefficient")

    # ---- Context Parallel ----
    cp = parser.add_argument_group("Context Parallel")
    cp.add_argument("--ring_attn_size", type=int, default=1,
                     help="Ring attention group size")
    cp.add_argument("--ring_head_stride", type=int, default=1,
                     help="Number of heads per ring attention step")

    # ---- LoRA ----
    lora = parser.add_argument_group("LoRA (Parameter-Efficient Fine-Tuning)")
    lora.add_argument("--lora_rank", type=int, default=0,
                       help="LoRA rank (0 = disabled, typical: 16-128)")
    lora.add_argument("--lora_alpha", type=int, default=16,
                       help="LoRA alpha scaling factor")
    lora.add_argument("--lora_dropout", type=float, default=0.0,
                       help="LoRA dropout rate")
    lora.add_argument("--target_modules", type=str, nargs="*", default="all-linear",
                       help="Modules to apply LoRA to")
    lora.add_argument("--load_in_4bit", action="store_true", default=False,
                       help="Load base model in 4-bit (QLoRA)")

    # ---- Packing ----
    parser.add_argument("--packing_samples", action="store_true", default=False,
                         help="Pack multiple samples per sequence (requires Flash Attention)")

    # ---- Dataset ----
    data = parser.add_argument_group("Dataset")
    data.add_argument("--pretrain", type=str, required=True,
                       help="Pretrained model name or path (policy model)")
    data.add_argument("--ref_pretrain", type=str, default=None,
                       help="Reference model path (defaults to --pretrain)")
    data.add_argument("--dataset", type=str, required=True,
                       help="Training dataset path (HuggingFace Hub or local)")
    data.add_argument("--dataset_probs", type=str, default=None,
                       help="Sampling probabilities for multiple datasets")
    data.add_argument("--eval_dataset", type=str, default=None,
                       help="Evaluation dataset path")
    data.add_argument("--dataset_split", type=str, default="train")
    data.add_argument("--eval_split", type=str, default="test")
    data.add_argument("--max_samples", type=int, default=1000000,
                       help="Maximum number of training samples")
    data.add_argument("--max_len", type=int, default=8192,
                       help="Maximum sequence length in tokens")
    data.add_argument("--prompt_key", type=str, default=None,
                       help="JSON key for the prompt field")
    data.add_argument("--chosen_key", type=str, default="chosen",
                       help="JSON key for the chosen response field")
    data.add_argument("--rejected_key", type=str, default="rejected",
                       help="JSON key for the rejected response field")
    data.add_argument("--input_template", type=str, default=None,
                       help="Prompt template with {} placeholder")
    data.add_argument("--apply_chat_template", action="store_true", default=False,
                       help="Apply the model's chat template to format data")
    data.add_argument("--tokenizer_chat_template", type=str, default=None,
                       help="Override the tokenizer's default chat template")

    # ---- Logging ----
    log = parser.add_argument_group("Logging")
    log.add_argument("--logging_steps", type=int, default=1,
                      help="Log metrics every N steps")
    log.add_argument("--eval_steps", type=int, default=-1,
                      help="Evaluate every N steps (-1 = once per epoch)")
    log.add_argument("--use_wandb", type=str, default=None,
                      help="W&B API key or 'true' to use wandb login")
    log.add_argument("--wandb_org", type=str, default=None)
    log.add_argument("--wandb_group", type=str, default=None)
    log.add_argument("--wandb_project", type=str, default="openrlhf_train_dpo")
    log.add_argument("--wandb_run_name", type=str,
                      default="dpo_%s" % datetime.now().strftime("%m%dT%H:%M"))
    log.add_argument("--use_tensorboard", type=str, default=None,
                      help="TensorBoard log directory")

    # ---- Misc ----
    parser.add_argument("--use_ms", action="store_true", default=False,
                         help="Use ModelScope for model/dataset downloads")
    parser.add_argument("--use_ds_universal_ckpt", action="store_true", default=False)

    args = parser.parse_args()

    # Defaults
    if args.ref_pretrain is None or args.ref_pretrain == "":
        args.ref_pretrain = args.pretrain

    if args.input_template and "{}" not in args.input_template:
        logger.warning("'{}' not found in --input_template, setting to None")
        args.input_template = None

    if args.ring_attn_size > 1:
        assert args.packing_samples, "packing_samples must be enabled when using ring attention"

    if args.packing_samples and "flash_attention" not in args.attn_implementation:
        logger.warning("Enabling flash_attention_2 for --packing_samples")
        args.attn_implementation = "flash_attention_2"

    return args


def train(args: argparse.Namespace) -> None:
    """Execute the DPO training pipeline.

    Steps:
        1. Configure distributed strategy (DeepSpeed)
        2. Load policy and reference models
        3. Prepare preference dataset
        4. Setup optimizer and scheduler
        5. Train with DPO objective
        6. Save aligned model
    """
    from transformers.trainer import get_scheduler

    from src.data.dataset import PreferenceDataset
    from src.data.loader import blending_datasets
    from src.models.actor import Actor
    from src.training.trainer import DPOTrainer
    from src.utils.helpers import get_strategy, get_tokenizer

    # Step 1: Configure distributed strategy
    logger.info("Step 1/6: Configuring distributed strategy...")
    strategy = get_strategy(args)
    strategy.setup_distributed()

    # Step 2: Load policy and reference models
    logger.info("Step 2/6: Loading policy model from '%s'...", args.pretrain)
    model = Actor(
        args.pretrain,
        attn_implementation=args.attn_implementation,
        param_dtype=args.param_dtype,
        load_in_4bit=args.load_in_4bit,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        ds_config=strategy.get_ds_train_config(is_actor=True),
        packing_samples=args.packing_samples,
        use_liger_kernel=args.use_liger_kernel,
    )

    tokenizer = get_tokenizer(
        args.pretrain, model.model, "right", strategy,
        use_fast=not args.disable_fast_tokenizer,
    )

    logger.info("Loading reference model from '%s'...", args.ref_pretrain)
    ref_model = Actor(
        args.ref_pretrain,
        attn_implementation=args.attn_implementation,
        param_dtype=args.param_dtype,
        load_in_4bit=args.load_in_4bit,
        ds_config=strategy.get_ds_eval_config(offload=args.ref_offload),
        packing_samples=args.packing_samples,
    )
    if args.ref_offload:
        ref_model._offload = True
    get_tokenizer(
        args.pretrain, ref_model.model, "right", strategy,
        use_fast=not args.disable_fast_tokenizer,
    )

    # Gradient checkpointing
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": args.gradient_checkpointing_use_reentrant}
        )

    # Step 3: Prepare preference dataset
    logger.info("Step 3/6: Preparing preference dataset...")
    train_data = blending_datasets(
        args.dataset,
        args.dataset_probs,
        strategy,
        args.seed,
        max_count=args.max_samples,
        dataset_split=args.dataset_split,
    )
    train_data = train_data.select(range(min(args.max_samples, len(train_data))))
    train_dataset = PreferenceDataset(
        train_data, tokenizer, args.max_len, strategy,
        input_template=args.input_template, is_dpo=True,
    )
    train_dataloader = strategy.setup_dataloader(
        train_dataset, args.micro_train_batch_size, True, True, train_dataset.collate_fn,
    )

    eval_dataloader = None
    if args.eval_dataset:
        eval_data = blending_datasets(
            args.eval_dataset, None, strategy, dataset_split=args.eval_split,
        )
        eval_dataset = PreferenceDataset(
            eval_data, tokenizer, args.max_len, strategy,
            input_template=args.input_template, is_dpo=True,
        )
        eval_dataloader = strategy.setup_dataloader(
            eval_dataset, args.micro_train_batch_size, True, False, eval_dataset.collate_fn,
        )

    # Step 4: Setup optimizer and scheduler
    logger.info("Step 4/6: Setting up optimizer and scheduler...")
    optim = strategy.create_optimizer(
        model, lr=args.learning_rate, betas=args.adam_betas, weight_decay=args.l2,
    )

    num_update_steps_per_epoch = len(train_dataset) // args.train_batch_size
    max_steps = math.ceil(args.max_epochs * num_update_steps_per_epoch)
    scheduler = get_scheduler(
        args.lr_scheduler,
        optim,
        num_warmup_steps=math.ceil(max_steps * args.lr_warmup_ratio),
        num_training_steps=max_steps,
        scheduler_specific_kwargs={"min_lr": args.learning_rate * args.min_lr_ratio},
    )

    # Prepare models with strategy
    ((model, optim, scheduler), ref_model) = strategy.prepare(
        (model, optim, scheduler), ref_model,
    )

    # Load checkpoint if resuming
    consumed_samples = 0
    if args.load_checkpoint and os.path.exists(args.ckpt_path):
        _, states = strategy.load_ckpt(model.model, args.ckpt_path)
        consumed_samples = states["consumed_samples"]
        logger.info("Resumed from checkpoint: %s (consumed_samples=%d)", args.ckpt_path, consumed_samples)

    os.makedirs(args.save_path, exist_ok=True)

    # Step 5: Train with DPO objective
    logger.info("Step 5/6: Starting DPO training...")
    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        strategy=strategy,
        optim=optim,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        scheduler=scheduler,
        max_norm=args.max_norm,
        beta=args.beta,
        max_epochs=args.max_epochs,
        save_hf_ckpt=args.save_hf_ckpt,
        disable_ds_ckpt=args.disable_ds_ckpt,
    )
    trainer.fit(args, consumed_samples, num_update_steps_per_epoch)

    # Step 6: Save aligned model
    logger.info("Step 6/6: Saving aligned model to '%s'...", args.save_path)
    strategy.save_model(model, tokenizer, args.save_path)
    logger.info("DPO training complete. Model saved to %s", args.save_path)


if __name__ == "__main__":
    args = parse_args()
    train(args)
