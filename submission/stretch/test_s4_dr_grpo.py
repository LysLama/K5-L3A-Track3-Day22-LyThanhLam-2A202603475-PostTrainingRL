"""Bonus S4 tests: verify Dr. GRPO hand-worked example vs GRPO and DAPO."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo_objective import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_s4_hand_worked_advantages():
    rewards = [1.0, 0.0, 0.0, 1.0]
    dr_adv, dr_zero = dr_grpo_advantages(rewards, G=4)
    grpo_adv, grpo_zero = group_advantages(rewards, G=4)
    assert dr_adv == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert dr_zero == 0.0 and grpo_zero == 0.0
    assert grpo_adv[0] == pytest.approx(0.5 / ((1 / 3) ** 0.5 + 1e-4), abs=1e-6)


def test_s4_zero_std_group():
    adv, frac = dr_grpo_advantages([1.0, 1.0, 1.0, 1.0], G=4)
    assert adv == [0.0, 0.0, 0.0, 0.0] and frac == 1.0


def test_s4_hand_worked_loss_grpo_vs_dapo_vs_dr_grpo():
    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)


def test_s4_length_bias_removed():
    # Extending a wrong response (positive loss +1 per token) increases Dr. GRPO penalty
    # linearly (2/8 -> 4/8) instead of staying flat (1.0 -> 1.0) as in GRPO per-seq mean.
    short_wrong = [[1.0, 1.0]]
    long_wrong = [[1.0, 1.0, 1.0, 1.0]]
    assert aggregate_loss(short_wrong, [[1, 1]], "grpo") == aggregate_loss(long_wrong, [[1, 1, 1, 1]], "grpo")
    assert dr_grpo_aggregate_loss(long_wrong, [[1, 1, 1, 1]], max_len=4) == pytest.approx(
        2 * dr_grpo_aggregate_loss(short_wrong, [[1, 1]], max_len=4)
    )
