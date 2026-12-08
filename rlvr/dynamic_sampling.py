import math

def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    if (not isinstance(rewards, list)) or len(rewards) < 2:
        raise ValueError("rewards must be a list of at least two elements.")
    if not (isinstance(tol, float) or isinstance(tol, int)) or isinstance(tol, bool) or math.isnan(tol) or math.isinf(tol) or tol < 0:
        raise ValueError("tol must be a finite non-negative float.")
    for x in rewards:
        if isinstance(x, bool) or not (isinstance(x, float) or isinstance(x, int)) or math.isnan(x) or math.isinf(x):
            raise ValueError("All reward elements must be finite non-bool floats.")
    return max(rewards) - min(rewards) > tol

class DynamicSampler:
    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        if not (isinstance(need, int) and not isinstance(need, bool) and need > 0):
            raise ValueError("need must be a positive int (not bool).")
        if not (isinstance(max_rounds, int) and not isinstance(max_rounds, bool) and max_rounds > 0):
            raise ValueError("max_rounds must be a positive int (not bool).")
        if not (isinstance(tol, float) or isinstance(tol, int)) or isinstance(tol, bool) or math.isnan(tol) or math.isinf(tol) or tol < 0:
            raise ValueError("tol must be a finite non-negative float.")
        self.need = need
        self.rounds = 0
        self.groups_generated = 0
        self._tol = tol
        self._max_rounds = max_rounds
        self._kept = []
        self._spare = []
        self._done = False

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        if self.done():
            raise RuntimeError("offer() called after done().")
        results = []
        n = len(group_rewards)
        start_idx = self.groups_generated
        for offset, rewards in enumerate(group_rewards):
            idx = start_idx + offset
            try:
                sig = is_signal_group(rewards, self._tol)
            except Exception:
                raise
            if len(self._kept) < self.need and sig:
                self._kept.append(idx)
                results.append(idx)
            elif not sig:
                self._spare.append(idx)
        self.rounds += 1
        self.groups_generated += n
        return results.copy()

    def done(self) -> bool:
        return len(self._kept) >= self.need or self.rounds >= self._max_rounds

    def missing(self) -> int:
        x = self.need - len(self._kept)
        return x if x > 0 else 0

    def take(self) -> dict:
        if not self.done():
            raise RuntimeError("take() called before done().")
        n_kept = len(self._kept)
        n_fill = self.need - n_kept
        filled = []
        if n_fill > 0:
            filled = self._spare[:n_fill]
        return {
            "kept": self._kept.copy(),
            "filled": filled.copy(),
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": n_kept / self.need if self.need else 0.0
        }

# → skipped: full type annotations for local vars, input revalidation for non-public code, subclass hooks, statistics module usage, float/int combo cases beyond spec; add when requested or if API changes.
