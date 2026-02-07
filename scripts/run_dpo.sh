#!/bin/bash
# =====================================================
# DPO Training Launch Script
# =====================================================
# Example script for training Llama-3-8B with DPO
# on the OpenRLHF preference dataset mixture.
#
# Usage:
#   bash scripts/run_dpo.sh              # Local multi-GPU
#   bash scripts/run_dpo.sh slurm        # Skip local launch (for SLURM)
#
# Customize the training_commands below for your setup.
# =====================================================

set -x

read -r -d '' training_commands <<EOF
scripts.train \
   --save_path ./checkpoints/llama3-8b-dpo \
   --save_steps -1 \
   --logging_steps 1 \
   --eval_steps -1 \
   --train_batch_size 256 \
   --micro_train_batch_size 1 \
   --pretrain OpenRLHF/Llama-3-8b-sft-mixture \
   --param_dtype bf16 \
   --max_epochs 1 \
   --max_len 8192 \
   --zero_stage 3 \
   --learning_rate 5e-7 \
   --beta 0.1 \
   --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \
   --apply_chat_template \
   --chosen_key chosen \
   --rejected_key rejected \
   --attn_implementation flash_attention_2 \
   --load_checkpoint \
   --packing_samples \
   --gradient_checkpointing
EOF
    # Optional flags:
    # --use_wandb [WANDB_TOKEN]   # Enable W&B logging
    # --ipo                       # Use IPO loss variant
    # --label_smoothing 0.1       # Use cDPO with label smoothing
    # --ref_offload               # Offload reference model to CPU
    # --nll_loss_coef 0.1         # Add NLL regularization loss
    # --lora_rank 64              # Enable LoRA fine-tuning
    # --lora_alpha 128
    # --load_in_4bit              # Enable QLoRA

if [[ ${1} != "slurm" ]]; then
    deepspeed --module $training_commands
fi
