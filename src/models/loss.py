"""
Loss functions for DPO training.

Implements the DPO loss from Rafailov et al. (2023), with support for
IPO (Identity Preference Optimization) and cDPO (label-smoothed DPO)
variants.

References:
    - DPO: https://arxiv.org/abs/2305.18290
    - IPO: https://arxiv.org/abs/2310.12036
    - cDPO: https://ericmitchell.ai/cdpo.pdf
"""

import logging
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class DPOLoss(nn.Module):
    """Direct Preference Optimization loss.

    Computes the DPO objective that aligns a policy model toward chosen
    responses and away from rejected responses, relative to a frozen
    reference model.

    The loss operates on log-probability differences between the policy
    and reference models for chosen/rejected response pairs:

        logit = (pi_chosen - pi_rejected) - (ref_chosen - ref_rejected)

    For standard DPO, the loss is -log(sigmoid(beta * logit)).

    Args:
        beta: Temperature parameter controlling regularization strength.
            Higher beta = stronger KL constraint against the reference.
        label_smoothing: Label smoothing coefficient for cDPO (0 = standard DPO).
        ipo: Whether to use the IPO loss variant (squared hinge loss).
    """

    def __init__(
        self,
        beta: float = 0.1,
        label_smoothing: float = 0.0,
        ipo: bool = False,
    ) -> None:
        super().__init__()
        self.beta = beta
        self.label_smoothing = label_smoothing
        self.ipo = ipo
        logger.info(
            "DPOLoss initialized: beta=%.4f, label_smoothing=%.4f, ipo=%s",
            beta, label_smoothing, ipo,
        )

    def forward(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        reference_chosen_logps: torch.Tensor,
        reference_rejected_logps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the DPO loss.

        Args:
            policy_chosen_logps: Log-probs of chosen responses under the policy.
                Shape: (batch_size,)
            policy_rejected_logps: Log-probs of rejected responses under the policy.
                Shape: (batch_size,)
            reference_chosen_logps: Log-probs of chosen responses under the reference.
                Shape: (batch_size,)
            reference_rejected_logps: Log-probs of rejected responses under the reference.
                Shape: (batch_size,)

        Returns:
            Tuple of:
                - loss: Scalar DPO loss.
                - chosen_rewards: Implicit rewards for chosen responses. Shape: (batch_size,)
                - rejected_rewards: Implicit rewards for rejected responses. Shape: (batch_size,)
        """
        pi_logratios = policy_chosen_logps - policy_rejected_logps
        ref_logratios = reference_chosen_logps - reference_rejected_logps
        logits = pi_logratios - ref_logratios

        if self.ipo:
            # IPO: squared hinge loss (Eq. 17 of https://arxiv.org/abs/2310.12036)
            losses = (logits - 1 / (2 * self.beta)) ** 2
        else:
            # Standard DPO with optional label smoothing (cDPO)
            losses = (
                -F.logsigmoid(self.beta * logits) * (1 - self.label_smoothing)
                - F.logsigmoid(-self.beta * logits) * self.label_smoothing
            )

        loss = losses.mean()

        # Implicit rewards (detached for logging only)
        chosen_rewards = self.beta * (policy_chosen_logps - reference_chosen_logps).detach()
        rejected_rewards = self.beta * (policy_rejected_logps - reference_rejected_logps).detach()

        return loss, chosen_rewards, rejected_rewards
