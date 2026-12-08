import math

def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    # Validate input types
    if not isinstance(rewards, list):
        raise ValueError("rewards must be a list")
    if len(rewards) == 0:
        return ([], 0.0)
    if not isinstance(G, int) or G <= 0 or isinstance(G, bool):
        raise ValueError("G must be a positive integer")
    if not isinstance(eps, float) and not isinstance(eps, int) or isinstance(eps, bool) or eps < 0 or not math.isfinite(eps):
        raise ValueError("Invalid eps")
    if scale not in {"group", "batch", "none"}:
        raise ValueError("scale must be one of 'group','batch','none'")
    n = len(rewards)
    if n % G != 0:
        raise ValueError("Length of rewards must be multiple of G")
    for x in rewards:
        if isinstance(x, bool) or not (isinstance(x, float) or isinstance(x, int)) or not math.isfinite(x):
            raise ValueError("rewards must be finite real numbers")
    N_groups = n // G

    # Batch std if needed
    if scale == "batch":
        mean_all = sum(rewards) / n
        if n == 1:
            batch_std = 0.0
        else:
            ss = sum((x - mean_all) ** 2 for x in rewards)
            batch_std = math.sqrt(ss / (n - 1))
        batch_zero_std = batch_std <= 1e-8

    adv: list[float] = []
    zero_std_count = 0

    for gi in range(N_groups):
        group = rewards[gi * G: (gi + 1) * G]
        mean_g = sum(group) / G
        if G == 1:
            std_g = 0.0
        else:
            ss = sum((x - mean_g) ** 2 for x in group)
            std_g = math.sqrt(ss / (G - 1))
        # zero-std checking
        if scale == "group":
            zerostd = std_g <= 1e-8
        elif scale == "batch":
            zerostd = batch_zero_std
        else:
            zerostd = std_g <= 1e-8
        if zerostd:
            zero_std_count += 1
        # denominator
        if scale == "group":
            denom = std_g + eps
        elif scale == "batch":
            denom = batch_std + eps
        else: # none
            denom = 1.0
        # No division by zero: per doc "If denominator == 0, advantage is 0"
        for x in group:
            if denom == 0:
                adv.append(0.0)
            else:
                adv.append((x - mean_g) / denom)
    return (adv, zero_std_count / N_groups)

def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    # Validate types and values
    if isinstance(ratio, bool) or not (isinstance(ratio, float) or isinstance(ratio, int)) or not math.isfinite(ratio) or ratio < 0:
        raise ValueError("ratio must be finite, non-negative, not bool")
    if isinstance(adv, bool) or not (isinstance(adv, float) or isinstance(adv, int)) or not math.isfinite(adv):
        raise ValueError("adv must be finite float or int, not bool")
    if isinstance(eps_low, bool) or not (isinstance(eps_low, float) or isinstance(eps_low, int)) or eps_low < 0 or not math.isfinite(eps_low):
        raise ValueError("Invalid eps_low")
    if eps_high is None:
        eps_high_val = eps_low
    elif isinstance(eps_high, bool) or not (isinstance(eps_high, float) or isinstance(eps_high, int)) or eps_high < 0 or not math.isfinite(eps_high):
        raise ValueError("Invalid eps_high")
    else:
        eps_high_val = eps_high
    if eps_high is None:
        eps_high_val = eps_low
    # Clamp
    low = 1.0 - eps_low
    high = 1.0 + eps_high_val
    clipped = max(low, min(high, ratio))
    original = ratio * adv
    clipped_val = clipped * adv
    return -min(original, clipped_val)

def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    # Validate
    if not (isinstance(per_token, list) and isinstance(mask, list)):
        raise ValueError("per_token and mask must be lists of lists")
    if len(per_token) != len(mask):
        raise ValueError("per_token and mask must have same outer length")
    if loss_type not in {"grpo", "dapo"}:
        raise ValueError("loss_type must be 'grpo' or 'dapo'")
    m = len(per_token)
    if m == 0:
        return 0.0
    total_sum = 0.0
    total_count = 0
    comp_means = []
    for row_tokens, row_mask in zip(per_token, mask):
        if not (isinstance(row_tokens, list) and isinstance(row_mask, list)):
            raise ValueError("Each row should be list")
        if len(row_tokens) != len(row_mask):
            raise ValueError("Each token/mask row must have same length")
        kept = []
        for tok, ms in zip(row_tokens, row_mask):
            if isinstance(tok, bool) or not (isinstance(tok, float) or isinstance(tok, int)) or not math.isfinite(tok):
                raise ValueError("All per_token must be finite numbers")
            if ms not in (0, 1):
                raise ValueError("mask entries must be 0 or 1")
            if ms == 1:
                kept.append(tok)
        if loss_type == "grpo":
            if kept:
                comp_mean = sum(kept) / len(kept)
                comp_means.append(comp_mean)
            else:
                comp_means.append(0.0)
        else:
            total_sum += sum(kept)
            total_count += len(kept)
    if loss_type == "grpo":
        if len(comp_means) == 0:
            return 0.0
        return sum(comp_means) / len(comp_means)
    else:
        if total_count == 0:
            return 0.0
        return total_sum / total_count

# → skipped: no type narrowing helpers, no dataclasses, no "for later" structure; add when code reuse or complexity increases.
# → skipped: custom float comparison helpers, use math stdlib only; add when needed for more complex float handling.
# → skipped: logging, tracing, batch error messages; add when observing failures in practice.
