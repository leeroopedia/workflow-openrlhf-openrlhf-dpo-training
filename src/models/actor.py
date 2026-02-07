"""
Actor model wrapper for DPO training.

Wraps a HuggingFace causal language model with optional LoRA adapters
and quantization support. Used for both the trainable policy model
and the frozen reference model.
"""

import logging
from typing import Dict, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class Actor(nn.Module):
    """Wraps a pretrained causal LM for use as a DPO policy or reference model.

    Supports:
    - Full fine-tuning or LoRA parameter-efficient training
    - 4-bit quantization via bitsandbytes (QLoRA)
    - DeepSpeed ZeRO-3 integration
    - Flash Attention 2 acceleration

    Args:
        pretrain_or_model: HuggingFace model ID or local path.
        attn_implementation: Attention backend (e.g. 'flash_attention_2', 'eager').
        param_dtype: Model precision ('bf16' or 'fp16').
        load_in_4bit: Whether to load with 4-bit quantization.
        lora_rank: LoRA rank (0 disables LoRA).
        lora_alpha: LoRA alpha scaling factor.
        lora_dropout: Dropout rate for LoRA layers.
        target_modules: Which modules to apply LoRA to.
        ds_config: DeepSpeed config dict (enables ZeRO-3 when provided).
        packing_samples: Whether to support sample packing.
        use_liger_kernel: Whether to enable Liger Kernel optimizations.
    """

    def __init__(
        self,
        pretrain_or_model: str,
        attn_implementation: str = "flash_attention_2",
        param_dtype: str = "bf16",
        load_in_4bit: bool = False,
        lora_rank: int = 0,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        target_modules: Optional[str] = None,
        ds_config: Optional[Dict] = None,
        packing_samples: bool = False,
        use_liger_kernel: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()

        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        from transformers.integrations.deepspeed import HfDeepSpeedConfig

        from src.utils.helpers import convert_to_torch_dtype

        torch_dtype = convert_to_torch_dtype(param_dtype)

        # Initialize DeepSpeed config for ZeRO-3
        dschf = None
        if ds_config is not None and ds_config.get("zero_optimization", {}).get("stage") == 3:
            dschf = HfDeepSpeedConfig(ds_config)

        # 4-bit quantization config
        quantization_config = None
        if load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        # Liger Kernel optimization
        if use_liger_kernel:
            try:
                from liger_kernel.transformers import AutoLigerKernelForCausalLM
                self.model = AutoLigerKernelForCausalLM.from_pretrained(
                    pretrain_or_model,
                    attn_implementation=attn_implementation,
                    torch_dtype=torch_dtype,
                    trust_remote_code=True,
                    quantization_config=quantization_config,
                )
                logger.info("Loaded model with Liger Kernel: %s", pretrain_or_model)
            except ImportError:
                logger.warning("liger-kernel not installed, falling back to standard model")
                use_liger_kernel = False

        if not use_liger_kernel:
            self.model = AutoModelForCausalLM.from_pretrained(
                pretrain_or_model,
                attn_implementation=attn_implementation,
                torch_dtype=torch_dtype,
                trust_remote_code=True,
                quantization_config=quantization_config,
            )
            logger.info("Loaded model: %s", pretrain_or_model)

        self.packing_samples = packing_samples

        # Apply LoRA if rank > 0
        if lora_rank > 0:
            from peft import LoraConfig, TaskType, get_peft_model

            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules if target_modules != "all-linear" else "all-linear",
                bias="none",
            )
            self.model = get_peft_model(self.model, lora_config)
            logger.info(
                "Applied LoRA: rank=%d, alpha=%d, dropout=%.2f",
                lora_rank, lora_alpha, lora_dropout,
            )
            self.model.print_trainable_parameters()

    @property
    def config(self):
        """Access the underlying model config."""
        return self.model.config

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_output: bool = False,
        return_logprobs: bool = False,
        **kwargs,
    ):
        """Forward pass through the model.

        Args:
            input_ids: Input token IDs of shape (batch, seq_len).
            attention_mask: Attention mask of shape (batch, seq_len).
            return_output: Whether to return the full model output.
            return_logprobs: Whether to return per-token log probabilities.

        Returns:
            If return_logprobs: tuple of (log_probs, output)
            Otherwise: model output logits.
        """
        # Remove unsupported kwargs
        kwargs.pop("ring_attn_group", None)

        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )

        if return_logprobs:
            # Compute per-token log-probabilities
            logits = output.logits[:, :-1, :]  # shift logits
            labels = input_ids[:, 1:]  # shift labels
            log_probs = torch.log_softmax(logits, dim=-1)
            per_token_logps = torch.gather(
                log_probs, dim=-1, index=labels.unsqueeze(-1)
            ).squeeze(-1)
            if return_output:
                return per_token_logps, output
            return per_token_logps

        if return_output:
            return output.logits, output
        return output.logits

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing on the underlying model."""
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )
