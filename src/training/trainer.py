"""
DPO Trainer.

Implements the training loop for Direct Preference Optimization,
including forward passes through both policy and reference models,
DPO loss computation, gradient updates, evaluation, and checkpointing.
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer
from tqdm import tqdm

from src.models.loss import DPOLoss

logger = logging.getLogger(__name__)


class DPOTrainer:
    """Trainer for Direct Preference Optimization.

    Manages the full DPO training loop: iterating over preference pairs,
    computing log-probabilities under the policy and reference models,
    calculating the DPO loss, and updating the policy.

    Args:
        model: The trainable policy model.
        ref_model: The frozen reference model.
        strategy: DeepSpeed training strategy.
        tokenizer: Tokenizer for the model.
        optim: Optimizer for the policy model.
        train_dataloader: DataLoader for training data.
        eval_dataloader: DataLoader for evaluation data (optional).
        scheduler: Learning rate scheduler.
        max_norm: Maximum gradient norm for clipping.
        beta: DPO temperature / regularization coefficient.
        max_epochs: Number of training epochs.
        save_hf_ckpt: Whether to save HuggingFace-format checkpoints.
        disable_ds_ckpt: Whether to skip DeepSpeed-format checkpoints.
    """

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module,
        strategy,
        tokenizer,
        optim: Optimizer,
        train_dataloader,
        eval_dataloader=None,
        scheduler=None,
        max_norm: float = 0.5,
        beta: float = 0.1,
        max_epochs: int = 2,
        save_hf_ckpt: bool = False,
        disable_ds_ckpt: bool = False,
    ) -> None:
        self.strategy = strategy
        self.model = model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.optimizer = optim
        self.scheduler = scheduler
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.epochs = max_epochs
        self.max_norm = max_norm
        self.beta = beta
        self.save_hf_ckpt = save_hf_ckpt
        self.disable_ds_ckpt = disable_ds_ckpt
        self.args = strategy.args

        # Initialize loss function
        self.loss_fn = DPOLoss(
            beta=self.beta,
            label_smoothing=getattr(self.args, "label_smoothing", 0.0),
            ipo=getattr(self.args, "ipo", False),
        )

        # Optional auxiliary losses
        self.aux_loss = getattr(self.args, "aux_loss_coef", 0) > 1e-8
        self.nll_loss = getattr(self.args, "nll_loss_coef", 0) > 1e-8

        # Logging backends
        self._wandb = None
        self._tensorboard = None
        self._setup_logging()

    def _setup_logging(self):
        """Initialize W&B or TensorBoard logging if configured."""
        if getattr(self.args, "use_wandb", None) and self.strategy.is_rank_0():
            try:
                import wandb
                self._wandb = wandb
                if not wandb.api.api_key:
                    wandb.login(key=self.args.use_wandb)
                wandb.init(
                    entity=getattr(self.args, "wandb_org", None),
                    project=getattr(self.args, "wandb_project", "openrlhf_train_dpo"),
                    group=getattr(self.args, "wandb_group", None),
                    name=getattr(self.args, "wandb_run_name", "dpo_run"),
                    config=vars(self.args) if hasattr(self.args, "__dict__") else {},
                    reinit=True,
                )
                wandb.define_metric("train/global_step")
                wandb.define_metric("train/*", step_metric="train/global_step", step_sync=True)
                wandb.define_metric("eval/global_step")
                wandb.define_metric("eval/*", step_metric="eval/global_step", step_sync=True)
                logger.info("W&B logging initialized")
            except ImportError:
                logger.warning("wandb not installed, skipping W&B logging")

        if (
            getattr(self.args, "use_tensorboard", None)
            and self._wandb is None
            and self.strategy.is_rank_0()
        ):
            try:
                from torch.utils.tensorboard import SummaryWriter
                log_dir = os.path.join(
                    self.args.use_tensorboard,
                    getattr(self.args, "wandb_run_name", "dpo_run"),
                )
                os.makedirs(log_dir, exist_ok=True)
                self._tensorboard = SummaryWriter(log_dir=log_dir)
                logger.info("TensorBoard logging initialized at %s", log_dir)
            except ImportError:
                logger.warning("tensorboard not installed, skipping TB logging")

    def fit(
        self,
        args,
        consumed_samples: int = 0,
        num_update_steps_per_epoch: Optional[int] = None,
    ) -> None:
        """Run the DPO training loop.

        Args:
            args: Training arguments namespace.
            consumed_samples: Number of samples already consumed (for checkpoint recovery).
            num_update_steps_per_epoch: Number of optimizer steps per epoch.
        """
        eval_steps = args.eval_steps if args.eval_steps != -1 else num_update_steps_per_epoch
        save_steps = args.save_steps if args.save_steps != -1 else float("inf")
        accumulated_gradient = getattr(self.strategy, "accumulated_gradient", 1)

        # Compute starting step/epoch from consumed_samples
        step = consumed_samples // args.train_batch_size * accumulated_gradient + 1
        start_epoch = consumed_samples // args.train_batch_size // num_update_steps_per_epoch if num_update_steps_per_epoch else 0
        consumed_samples_remaining = consumed_samples % (num_update_steps_per_epoch * args.train_batch_size) if num_update_steps_per_epoch else 0

        epoch_bar = tqdm(
            range(start_epoch, self.epochs),
            desc="Train epoch",
            disable=not self.strategy.is_rank_0(),
        )

        acc_sum = 0.0
        loss_sum = 0.0

        for epoch in range(start_epoch, self.epochs):
            # Set epoch for distributed sampler
            sampler = getattr(self.train_dataloader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(
                    epoch,
                    consumed_samples=0 if epoch > start_epoch else consumed_samples_remaining,
                )

            step_bar = tqdm(
                range(len(self.train_dataloader)),
                desc=f"Train step of epoch {epoch}",
                disable=not self.strategy.is_rank_0(),
            )

            self.model.train()
            self.ref_model.eval()

            for data in self.train_dataloader:
                chosen_ids, c_mask, reject_ids, r_mask, prompt_id_lens = data

                chosen_ids = chosen_ids.squeeze(1).to(torch.cuda.current_device())
                c_mask = c_mask.squeeze(1).to(torch.cuda.current_device())
                reject_ids = reject_ids.squeeze(1).to(torch.cuda.current_device())
                r_mask = r_mask.squeeze(1).to(torch.cuda.current_device())

                # Forward pass through policy model
                chosen_logps, rejected_logps, aux_loss, nll_loss = self.concatenated_forward(
                    self.model, chosen_ids, c_mask, reject_ids, r_mask, prompt_id_lens
                )

                # Forward pass through reference model (no gradients)
                with torch.no_grad():
                    ref_chosen_logps, ref_rejected_logps, _, _ = self.concatenated_forward(
                        self.ref_model, chosen_ids, c_mask, reject_ids, r_mask, prompt_id_lens
                    )

                # Compute DPO loss
                preference_loss, chosen_reward, reject_reward = self.loss_fn(
                    chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps
                )

                # Add auxiliary losses
                if not self.aux_loss:
                    aux_loss = 0
                if not self.nll_loss:
                    nll_loss = 0

                total_loss = (
                    preference_loss
                    + aux_loss * getattr(self.args, "aux_loss_coef", 0)
                    + nll_loss * getattr(self.args, "nll_loss_coef", 0)
                )

                # Backward and step
                self.strategy.backward(total_loss, self.model, self.optimizer)
                self.strategy.optimizer_step(self.optimizer, self.model, self.scheduler)

                # Metrics
                acc = (chosen_reward > reject_reward).float().mean().item()
                acc_sum += acc
                loss_sum += preference_loss.item()

                logs_dict = {
                    "loss": preference_loss.item(),
                    "acc": acc,
                    "chosen_reward": chosen_reward.mean().item(),
                    "reject_reward": reject_reward.mean().item(),
                    "lr": self.scheduler.get_last_lr()[0] if self.scheduler else 0,
                }
                if self.nll_loss and isinstance(nll_loss, torch.Tensor):
                    logs_dict["nll_loss"] = nll_loss.item()

                logs_dict = self.strategy.all_reduce(logs_dict)
                step_bar.set_postfix(logs_dict)
                step_bar.update()

                # Logging and checkpointing at accumulated gradient boundaries
                if step % accumulated_gradient == 0:
                    logs_dict["loss_mean"] = loss_sum / accumulated_gradient
                    logs_dict["acc_mean"] = acc_sum / accumulated_gradient
                    loss_sum = 0.0
                    acc_sum = 0.0
                    global_step = step // accumulated_gradient
                    client_states = {"consumed_samples": global_step * args.train_batch_size}
                    self._save_logs_and_checkpoints(
                        args, global_step, eval_steps, save_steps, logs_dict, client_states,
                    )

                step += 1

            epoch_bar.update()

        # Cleanup logging
        if self._wandb is not None and self.strategy.is_rank_0():
            self._wandb.finish()
        if self._tensorboard is not None and self.strategy.is_rank_0():
            self._tensorboard.close()

        logger.info("DPO training completed.")

    def _save_logs_and_checkpoints(
        self,
        args,
        global_step: int,
        eval_steps: int,
        save_steps: float,
        logs_dict: Dict,
        client_states: Dict,
    ) -> None:
        """Handle periodic logging, evaluation, and checkpoint saving."""
        logging_steps = getattr(args, "logging_steps", 1)

        if global_step % logging_steps == 0:
            if self._wandb is not None and self.strategy.is_rank_0():
                logs = {f"train/{k}": v for k, v in {**logs_dict, "global_step": global_step}.items()}
                self._wandb.log(logs)
            elif self._tensorboard is not None and self.strategy.is_rank_0():
                for k, v in logs_dict.items():
                    self._tensorboard.add_scalar(f"train/{k}", v, global_step)

        if eval_steps and global_step % eval_steps == 0 and self.eval_dataloader is not None:
            if len(self.eval_dataloader) > 0:
                self.evaluate(self.eval_dataloader, global_step)

        if save_steps and global_step % save_steps == 0:
            tag = f"global_step{global_step}"
            if not self.disable_ds_ckpt:
                self.strategy.save_ckpt(
                    self.model.model,
                    getattr(args, "ckpt_path", "./checkpoints/ds_ckpt"),
                    tag,
                    getattr(args, "max_ckpt_num", 3),
                    getattr(args, "max_ckpt_mem", int(1e8)),
                    client_states,
                )
            if self.save_hf_ckpt:
                save_path = os.path.join(getattr(args, "ckpt_path", "./checkpoints"), f"{tag}_hf")
                self.strategy.save_model(self.model, self.tokenizer, save_path)

    def evaluate(self, eval_dataloader, steps: int = 0) -> Dict[str, float]:
        """Run evaluation on the given dataloader.

        Args:
            eval_dataloader: DataLoader for evaluation data.
            steps: Current global step (for logging).

        Returns:
            Dict of evaluation metrics.
        """
        self.model.eval()
        acc_sum = 0.0
        loss_sum = 0.0
        times = 0

        with torch.no_grad():
            step_bar = tqdm(
                range(len(eval_dataloader)),
                desc=f"Eval stage of global_step {steps}",
                disable=not self.strategy.is_rank_0(),
            )

            for data in eval_dataloader:
                chosen_ids, c_mask, reject_ids, r_mask, prompt_id_lens = data
                chosen_ids = chosen_ids.squeeze(1).to(torch.cuda.current_device())
                c_mask = c_mask.squeeze(1).to(torch.cuda.current_device())
                reject_ids = reject_ids.squeeze(1).to(torch.cuda.current_device())
                r_mask = r_mask.squeeze(1).to(torch.cuda.current_device())

                chosen_logps, rejected_logps, _, _ = self.concatenated_forward(
                    self.model, chosen_ids, c_mask, reject_ids, r_mask, prompt_id_lens
                )
                ref_chosen_logps, ref_rejected_logps, _, _ = self.concatenated_forward(
                    self.ref_model, chosen_ids, c_mask, reject_ids, r_mask, prompt_id_lens
                )

                loss, chosen_reward, reject_reward = self.loss_fn(
                    chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps
                )
                acc_sum += (chosen_reward > reject_reward).float().mean().item()
                loss_sum += loss.item()
                times += 1
                step_bar.update()

        logs = {
            "eval_loss": loss_sum / max(times, 1),
            "acc_mean": acc_sum / max(times, 1),
        }
        logs = self.strategy.all_reduce(logs)
        step_bar.set_postfix(logs)

        if self.strategy.is_rank_0():
            if self._wandb is not None:
                self._wandb.log({f"eval/{k}": v for k, v in {**logs, "global_step": steps}.items()})
            elif self._tensorboard is not None:
                for k, v in logs.items():
                    self._tensorboard.add_scalar(f"eval/{k}", v, steps)

        self.model.train()
        return logs

    def concatenated_forward(
        self,
        model: nn.Module,
        chosen_ids: torch.Tensor,
        c_mask: torch.Tensor,
        reject_ids: torch.Tensor,
        r_mask: torch.Tensor,
        prompt_id_lens: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a concatenated forward pass on chosen + rejected inputs.

        Concatenates chosen and rejected sequences into one batch for a
        single forward pass (more efficient than two separate passes).

        Args:
            model: Policy or reference model.
            chosen_ids: Token IDs for chosen responses.
            c_mask: Attention mask for chosen responses.
            reject_ids: Token IDs for rejected responses.
            r_mask: Attention mask for rejected responses.
            prompt_id_lens: Length of the prompt portion for loss masking.

        Returns:
            Tuple of (chosen_logps, rejected_logps, aux_loss, nll_loss).
        """
        input_ids, att_masks, doubled_prompt_lens = self._concatenated_inputs(
            chosen_ids, c_mask, reject_ids, r_mask, prompt_id_lens
        )

        log_probs, output = model(
            input_ids,
            attention_mask=att_masks,
            return_output=True,
            return_logprobs=True,
        )

        all_logps_sum, all_logps_mean = self._get_batch_logps(
            log_probs, att_masks, doubled_prompt_lens
        )

        chosen_logps = all_logps_sum[:chosen_ids.shape[0]]
        rejected_logps = all_logps_sum[chosen_ids.shape[0]:]

        aux_loss = output.aux_loss if hasattr(output, "aux_loss") else torch.tensor(0.0)
        nll_loss = -all_logps_mean[:chosen_ids.shape[0]].mean()

        return chosen_logps, rejected_logps, aux_loss, nll_loss

    def _concatenated_inputs(
        self,
        chosen_ids: torch.Tensor,
        c_mask: torch.Tensor,
        reject_ids: torch.Tensor,
        r_mask: torch.Tensor,
        prompt_id_lens: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """Concatenate chosen and rejected inputs into a single batch."""

        def _pad_to_length(tensor, length, pad_value, dim=-1):
            if tensor.size(dim) >= length:
                return tensor
            pad_size = list(tensor.shape)
            pad_size[dim] = length - tensor.size(dim)
            return torch.cat(
                [tensor, pad_value * torch.ones(*pad_size, dtype=tensor.dtype, device=tensor.device)],
                dim=dim,
            )

        max_len = max(chosen_ids.shape[1], reject_ids.shape[1])
        input_ids = torch.cat([
            _pad_to_length(chosen_ids, max_len, self.tokenizer.pad_token_id),
            _pad_to_length(reject_ids, max_len, self.tokenizer.pad_token_id),
        ], dim=0)

        max_mask_len = max(c_mask.shape[1], r_mask.shape[1])
        att_masks = torch.cat([
            _pad_to_length(c_mask, max_mask_len, 0),
            _pad_to_length(r_mask, max_mask_len, 0),
        ], dim=0)

        return input_ids, att_masks, prompt_id_lens * 2

    @staticmethod
    def _get_batch_logps(
        per_token_logps: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_id_lens: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute sum and mean log-probs over response tokens only.

        Masks out prompt tokens so only response tokens contribute to
        the log-probability computation.

        Args:
            per_token_logps: Per-token log-probs. Shape: (batch, seq_len-1).
            attention_mask: Attention mask. Shape: (batch, seq_len).
            prompt_id_lens: Prompt lengths for each example.

        Returns:
            Tuple of (logprobs_sums, logprobs_means) each of shape (batch,).
        """
        loss_masks = attention_mask.clone().bool()
        for mask, source_len in zip(loss_masks, prompt_id_lens):
            mask[:source_len] = False
        loss_masks = loss_masks[:, 1:]  # Align with shifted logprobs

        logprobs_sums = (per_token_logps * loss_masks).sum(-1)
        logprobs_means = (per_token_logps * loss_masks).sum(-1) / loss_masks.sum(-1).clamp(min=1)

        return logprobs_sums, logprobs_means
