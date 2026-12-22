from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from prime_rl.configs.algorithm import GRPOAlgoConfig
from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.orchestrator.algo.think_format import check_rollout_think_format
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.orchestrator.types import Rollout
    from prime_rl.utils.client import InferencePool


def _count_think_tokens(rollout: Rollout, think_end_token_id: int) -> int:
    """Count sampled tokens in the <think>...</think> block of a rollout.

    Scans each branch's token stream for the first occurrence of
    ``think_end_token_id`` among sampled tokens and returns the count of
    sampled tokens up to and including that boundary. If ``</think>`` is
    never found (e.g. the model skipped the block entirely or was truncated
    before closing it), returns the total sampled token count — the same
    value ``num_output_tokens`` would give, so the penalty degrades
    gracefully rather than rewarding a missing think block.
    """
    total = 0
    for branch in rollout.branches:
        for tok_id, is_sampled in zip(branch.token_ids, branch.sampled_mask):
            if not is_sampled:
                continue
            total += 1
            if tok_id == think_end_token_id:
                return total
    return total


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the group mean (optionally
    length-shaped); action tokens feed the ``rl`` loss."""

    def __init__(self, config: GRPOAlgoConfig, policy_pool: InferencePool):
        super().__init__(config, policy_pool)
        self.length_penalty = config.length_penalty
        self.think_format_penalty = config.think_format_penalty
        self.min_group_reward = config.min_group_reward
        self.max_group_reward = config.max_group_reward
        self.min_group_reward_std = config.min_group_reward_std

    async def score_group(self, group: list[Rollout]) -> None:
        raw_rewards = [rollout.reward for rollout in group]
        if self.think_format_penalty is not None:
            fmt_cfg = self.think_format_penalty
            adjusted_rewards: list[float] = []
            for rollout, rew in zip(group, raw_rewards, strict=True):
                res = check_rollout_think_format(rollout, fmt_cfg)
                rollout.metrics["think_format_valid"] = 1.0 if res.valid else 0.0
                if res.valid:
                    adjusted_rewards.append(rew)
                elif fmt_cfg.zero_reward_on_violation:
                    adjusted_rewards.append(0.0)
                else:
                    adjusted_rewards.append(rew - fmt_cfg.penalty)
            rewards = torch.tensor(adjusted_rewards, dtype=torch.float32)
        else:
            rewards = torch.tensor(raw_rewards, dtype=torch.float32)
        mean_reward = rewards.mean().item()
        std_reward = rewards.std().item()
        for rollout, adjusted in zip(group, rewards.tolist(), strict=True):
            rollout.metrics["reward_after_format"] = adjusted
            rollout.metrics["group_mean_reward"] = mean_reward

        # Initialise drop indicators to 0.0 so the mean across all rollouts is a true rate.
        # Only written when the threshold is active, to avoid polluting WandB with always-zero metrics.
        if self.min_group_reward is not None:
            for rollout in group:
                rollout.metrics["group_dropped_low_reward"] = 0.0
        if self.max_group_reward is not None:
            for rollout in group:
                rollout.metrics["group_dropped_high_reward"] = 0.0
        if self.min_group_reward_std is not None:
            for rollout in group:
                rollout.metrics["group_dropped_low_std"] = 0.0

        if self.min_group_reward is not None and mean_reward < self.min_group_reward:
            get_logger().debug(f"Dropping group (mean={mean_reward:.3f} < min_group_reward={self.min_group_reward})")
            for rollout in group:
                rollout.metrics["group_dropped_low_reward"] = 1.0
                rollout.assign_advantages(0.0)
            return
        if self.max_group_reward is not None and mean_reward > self.max_group_reward:
            get_logger().debug(f"Dropping group (mean={mean_reward:.3f} > max_group_reward={self.max_group_reward})")
            for rollout in group:
                rollout.metrics["group_dropped_high_reward"] = 1.0
                rollout.assign_advantages(0.0)
            return
        if self.min_group_reward_std is not None and std_reward < self.min_group_reward_std:
            get_logger().debug(
                f"Dropping group (std={std_reward:.3f} < min_group_reward_std={self.min_group_reward_std})"
            )
            for rollout in group:
                rollout.metrics["group_dropped_low_std"] = 1.0
                rollout.assign_advantages(0.0)
            return

        length_penalty = self.length_penalty
        if length_penalty is None:
            shaped_rewards = rewards
            advantages = rewards - rewards.mean()
        else:
            if length_penalty.think_end_token_id is not None:
                output = torch.tensor(
                    [_count_think_tokens(r, length_penalty.think_end_token_id) for r in group],
                    dtype=rewards.dtype,
                )
                for rollout, n in zip(group, output.tolist()):
                    rollout.metrics["num_think_tokens"] = n
            else:
                output = torch.tensor([rollout.num_output_tokens for rollout in group], dtype=rewards.dtype)
            total = torch.tensor([rollout.num_total_tokens for rollout in group], dtype=rewards.dtype)
            turns = torch.tensor([rollout.num_turns for rollout in group], dtype=rewards.dtype)
            input = total - output
            penalty_frac = (
                length_penalty.num_output_tokens_weight * (output / output.max().clamp(min=1))
                + length_penalty.num_input_tokens_weight * (input / input.max().clamp(min=1))
                + length_penalty.num_turns_weight * (turns / turns.max().clamp(min=1))
            )
            penalty = rewards.mean() * penalty_frac
            shaped_rewards = rewards - penalty
            advantages = shaped_rewards - shaped_rewards.mean()
        for rollout, shaped in zip(group, shaped_rewards.tolist(), strict=True):
            rollout.metrics["reward_after_length_penalty"] = shaped
        abs_advantages = advantages.abs().tolist()
        for rollout, advantage, abs_advantage in zip(group, advantages.tolist(), abs_advantages, strict=True):
            rollout.metrics["abs_advantage"] = abs_advantage
            rollout.assign_advantages(advantage)
