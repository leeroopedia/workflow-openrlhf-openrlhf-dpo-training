"""Tests for DPO loss functions."""

import torch
import pytest

from src.models.loss import DPOLoss


class TestDPOLoss:
    """Tests for the DPOLoss class."""

    def test_standard_dpo_loss(self):
        """Standard DPO loss should decrease when policy prefers chosen over rejected."""
        loss_fn = DPOLoss(beta=0.1, label_smoothing=0.0, ipo=False)

        # Policy strongly prefers chosen
        policy_chosen = torch.tensor([-1.0, -0.5])
        policy_rejected = torch.tensor([-3.0, -2.5])
        ref_chosen = torch.tensor([-2.0, -1.5])
        ref_rejected = torch.tensor([-2.0, -1.5])

        loss, chosen_rewards, rejected_rewards = loss_fn(
            policy_chosen, policy_rejected, ref_chosen, ref_rejected
        )

        assert loss.ndim == 0  # scalar
        assert loss.item() >= 0  # DPO loss is non-negative
        assert (chosen_rewards > rejected_rewards).all()

    def test_ipo_loss(self):
        """IPO loss should use squared hinge formulation."""
        loss_fn = DPOLoss(beta=0.1, ipo=True)

        policy_chosen = torch.tensor([-1.0])
        policy_rejected = torch.tensor([-2.0])
        ref_chosen = torch.tensor([-1.5])
        ref_rejected = torch.tensor([-1.5])

        loss, chosen_rewards, rejected_rewards = loss_fn(
            policy_chosen, policy_rejected, ref_chosen, ref_rejected
        )

        assert loss.ndim == 0
        assert loss.item() >= 0

    def test_label_smoothing(self):
        """Label smoothing should produce different loss than standard DPO."""
        standard = DPOLoss(beta=0.1, label_smoothing=0.0)
        smoothed = DPOLoss(beta=0.1, label_smoothing=0.1)

        policy_chosen = torch.tensor([-1.0, -0.5])
        policy_rejected = torch.tensor([-3.0, -2.5])
        ref_chosen = torch.tensor([-2.0, -1.5])
        ref_rejected = torch.tensor([-2.0, -1.5])

        loss_std, _, _ = standard(policy_chosen, policy_rejected, ref_chosen, ref_rejected)
        loss_smooth, _, _ = smoothed(policy_chosen, policy_rejected, ref_chosen, ref_rejected)

        assert not torch.allclose(loss_std, loss_smooth)

    def test_beta_scaling(self):
        """Higher beta should amplify the reward difference."""
        low_beta = DPOLoss(beta=0.01)
        high_beta = DPOLoss(beta=1.0)

        policy_chosen = torch.tensor([-1.0])
        policy_rejected = torch.tensor([-2.0])
        ref_chosen = torch.tensor([-1.5])
        ref_rejected = torch.tensor([-1.5])

        _, cr_low, rr_low = low_beta(policy_chosen, policy_rejected, ref_chosen, ref_rejected)
        _, cr_high, rr_high = high_beta(policy_chosen, policy_rejected, ref_chosen, ref_rejected)

        # Higher beta should produce larger absolute reward differences
        diff_low = (cr_low - rr_low).abs()
        diff_high = (cr_high - rr_high).abs()
        assert (diff_high > diff_low).all()

    def test_equal_logprobs_zero_reward(self):
        """When policy matches reference, rewards should be zero."""
        loss_fn = DPOLoss(beta=0.1)

        logps = torch.tensor([-1.5, -2.0])
        _, chosen_rewards, rejected_rewards = loss_fn(logps, logps, logps, logps)

        assert torch.allclose(chosen_rewards, torch.zeros_like(chosen_rewards))
        assert torch.allclose(rejected_rewards, torch.zeros_like(rejected_rewards))
