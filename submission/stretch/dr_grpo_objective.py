"""Bonus S4: Dr. GRPO (Liu et al., 2025) objective variant with hand-worked example."""

import math


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Mean-centered advantages without std division (removes difficulty bias)."""
    if type(G) is not int or G < 2:
        raise ValueError("G must be an int >= 2")
    if not isinstance(rewards, list) or not rewards or len(rewards) % G != 0:
        raise ValueError("rewards must be a non-empty list divisible by G")
    vals = []
    for r in rewards:
        if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r):
            raise ValueError("rewards must contain finite numbers")
        vals.append(float(r))
    advs: list[float] = []
    zero_groups = 0
    for start in range(0, len(vals), G):
        grp = vals[start : start + G]
        mean = sum(grp) / G
        if max(grp) - min(grp) == 0.0:
            zero_groups += 1
        advs.extend(x - mean for x in grp)
    return advs, zero_groups / (len(vals) // G)


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Constant-denominator loss sum(masked_loss) / (N * max_len) (removes length bias)."""
    if type(max_len) is not int or max_len < 1 or len(per_token) != len(mask):
        raise ValueError("Invalid max_len or mismatched per_token/mask lengths")
    if not per_token:
        return 0.0
    total = 0.0
    for row_l, row_m in zip(per_token, mask):
        if len(row_l) != len(row_m):
            raise ValueError("Row length mismatch")
        for loss_val, m in zip(row_l, row_m):
            if m not in (0, 1) or isinstance(m, bool):
                raise ValueError("mask values must be 0 or 1")
            if m == 1:
                total += float(loss_val)
    return total / (len(per_token) * max_len)
