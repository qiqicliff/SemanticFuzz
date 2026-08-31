"""
Token counting and cost estimation for flashfuzz_.
"""

from .config import PRICING_PER_1M_INPUT, PRICING_PER_1M_OUTPUT


class CostTracker:
    """Accumulates token counts and computes cost. Thread-safe."""

    def __init__(self):
        self.total_tokens_in = 0
        self.total_tokens_out = 0
        self._lock = __import__('threading').Lock()

    def add(self, tokens_in: int, tokens_out: int) -> float:
        """Register token usage. Returns cost in USD."""
        with self._lock:
            self.total_tokens_in += tokens_in
            self.total_tokens_out += tokens_out
        return self._cost(tokens_in, tokens_out)

    @staticmethod
    def _cost(tokens_in: int, tokens_out: int) -> float:
        return (
            tokens_in / 1_000_000 * PRICING_PER_1M_INPUT
            + tokens_out / 1_000_000 * PRICING_PER_1M_OUTPUT
        )

    @property
    def total_cost(self) -> float:
        return self._cost(self.total_tokens_in, self.total_tokens_out)

    def reset(self) -> None:
        self.total_tokens_in = 0
        self.total_tokens_out = 0

    def summary(self) -> dict:
        return {
            "tokens_in": self.total_tokens_in,
            "tokens_out": self.total_tokens_out,
            "cost_usd": round(self.total_cost, 6),
        }
