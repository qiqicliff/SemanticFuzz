"""
Token counting and cost estimation.

Since the local LLM endpoints (Qwen models) may not always return
`usage` fields, we provide:
1. Exact token counting via the API response (when available)
2. Estimation via character-based heuristic (fallback)

Pricing uses OpenAI GPT-4o standard as reference:
  - Input:  $2.50 / 1M tokens
  - Output: $10.00 / 1M tokens
"""

from .config import PRICING_PER_1M_INPUT, PRICING_PER_1M_OUTPUT


class CostTracker:
    """Accumulates token counts and computes cost. Thread-safe."""

    def __init__(self):
        self.total_tokens_in = 0
        self.total_tokens_out = 0
        self._lock = __import__('threading').Lock()

    def add(self, tokens_in: int, tokens_out: int) -> float:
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

    def reset(self):
        self.total_tokens_in = 0
        self.total_tokens_out = 0

    def summary(self) -> dict:
        return {
            "tokens_in": self.total_tokens_in,
            "tokens_out": self.total_tokens_out,
            "cost_usd": round(self.total_cost, 6),
        }


def extract_usage(response) -> tuple:
    """
    Extract (tokens_in, tokens_out) from an OpenAI response object.

    If the response has a `usage` attribute, use exact counts.
    Otherwise, estimate using 1 token ≈ 3 characters (conservative for
    Chinese/English mixed text).
    """
    try:
        usage = response.usage
        return usage.prompt_tokens or 0, usage.completion_tokens or 0
    except AttributeError:
        pass

    # Fallback: character-based estimation
    try:
        content = response.choices[0].message.content or ""
        # ~3 characters per token for mixed CN/EN; rough but useful
        tokens_out = max(1, len(content) // 3)
        return 0, tokens_out   # we don't have prompt for fallback
    except Exception:
        return 0, 0


def estimate_tokens(text: str) -> int:
    """
    Rough token count estimation.
    1 token ≈ 3 characters for mixed Chinese/English text.
    """
    return max(1, len(text) // 3)
