"""
Unified LLM client with token tracking and cost estimation.

Wraps multiple OpenAI-compatible endpoints behind semantic names and
automatically tracks token usage for cost reporting.
"""

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from typing import Optional

from openai import OpenAI

from .config import ENDPOINTS, LLMEndpoint
from .cost_tracker import CostTracker, extract_usage, estimate_tokens
from .logger import app_logger, stats_logger


class LLMClient:
    """
    Manages multiple LLM endpoints with per-call token tracking.

    Usage:
        client = LLMClient()
        result = client.chat("client", messages)
        # tokens are automatically accumulated in client.cost_tracker
    """

    def __init__(self):
        self._clients: dict = {}
        self._client_lock = __import__('threading').Lock()
        self.cost_tracker = CostTracker()

    def _get_openai_client(self, endpoint_name: str) -> OpenAI:
        """Lazily create and cache OpenAI client instances."""
        if endpoint_name not in self._clients:
            cfg = ENDPOINTS.get(endpoint_name)
            if cfg is None:
                raise ValueError(
                    f"Unknown endpoint '{endpoint_name}'. "
                    f"Available: {list(ENDPOINTS.keys())}"
                )
            self._clients[endpoint_name] = OpenAI(
                api_key=cfg.api_key,
                base_url=cfg.base_url,
                timeout=cfg.timeout,
                max_retries=cfg.max_retries,
            )
        return self._clients[endpoint_name]

    def _get_config(self, endpoint_name: str) -> LLMEndpoint:
        cfg = ENDPOINTS.get(endpoint_name)
        if cfg is None:
            raise ValueError(f"Unknown endpoint '{endpoint_name}'.")
        return cfg

    def chat(
        self,
        endpoint_name: str,
        messages: list,
        *,
        timeout: int = 60,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        step: str = "",
        api_name: str = "",
    ) -> str:
        """
        Send a chat completion request with timeout control.

        Args:
            endpoint_name: Key in ENDPOINTS dict (e.g. "client", "client_")
            messages: OpenAI-format message list
            timeout: Total timeout (seconds) including network
            max_tokens: Override default max_tokens
            temperature: Sampling temperature (None = API default)
            step: Pipeline step name for logging
            api_name: API being processed for logging

        Returns:
            Response text, or empty string on failure.
        """
        cfg = self._get_config(endpoint_name)
        openai_client = self._get_openai_client(endpoint_name)
        model = cfg.model
        max_tokens_val = max_tokens or cfg.max_tokens

        t_start = time.time()

        # Direct call — no nested ThreadPoolExecutor (causes deadlocks with outer executors)
        try:
            response = openai_client.chat.completions.create(
                model=model,
                messages=messages,
                stream=False,
                timeout=cfg.timeout,
                max_tokens=max_tokens_val,
                temperature=temperature,
            )
        except Exception as e:
            elapsed = time.time() - t_start
            app_logger.error(f"[{api_name}] LLM call failed: {e}")
            stats_logger.llm_call(
                step=step, endpoint=endpoint_name, api_name=api_name,
                tokens_in=0, tokens_out=0, cost_usd=0.0,
                duration_sec=elapsed, success=False,
            )
            return ""

        elapsed = time.time() - t_start

        # Extract token usage
        tokens_in, tokens_out = extract_usage(response)
        if tokens_in == 0 and tokens_out == 0:
            prompt_text = " ".join(m.get("content", "") for m in messages)
            tokens_in = estimate_tokens(prompt_text)
            content = response.choices[0].message.content or ""
            tokens_out = estimate_tokens(content)

        cost = self.cost_tracker.add(tokens_in, tokens_out)

        stats_logger.llm_call(
            step=step, endpoint=endpoint_name, api_name=api_name,
            tokens_in=tokens_in, tokens_out=tokens_out,
            cost_usd=cost, duration_sec=elapsed, success=True,
        )

        return response.choices[0].message.content or ""

    def reset_tracker(self):
        """Reset accumulated token counts."""
        self.cost_tracker.reset()

    @property
    def total_cost(self) -> float:
        return self.cost_tracker.total_cost

    def cost_summary(self) -> dict:
        return self.cost_tracker.summary()


# Module-level singleton
_llm_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """Return the global LLMClient singleton."""
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client
