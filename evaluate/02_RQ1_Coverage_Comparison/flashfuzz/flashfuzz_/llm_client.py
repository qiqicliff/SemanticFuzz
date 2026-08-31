"""
Unified LLM client for flashfuzz_ with token tracking and cost estimation.
Wraps the OpenAI-compatible endpoint at 192.168.131.35:30000.
"""

import time
import json
import hashlib
import os
from typing import Optional

from openai import OpenAI

from .config import ENDPOINTS, LLMEndpoint, CACHE_DIR
from .cost_tracker import CostTracker


def _cache_key(model: str, messages: list) -> str:
    """Deterministic cache key from model + messages."""
    raw = model + json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class LLMClient:
    """
    Manages multiple LLM endpoints with per-call token tracking and caching.
    """

    def __init__(self):
        self._clients: dict = {}
        self._lock = __import__('threading').Lock()
        self.cost_tracker = CostTracker()

    def _get_openai_client(self, endpoint_name: str) -> OpenAI:
        if endpoint_name not in self._clients:
            cfg = ENDPOINTS.get(endpoint_name)
            if cfg is None:
                raise ValueError(f"Unknown endpoint '{endpoint_name}'.")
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
        max_tokens: Optional[int] = None,
        use_cache: bool = True,
    ) -> str:
        """
        Send a chat completion request.

        Args:
            endpoint_name: Key in ENDPOINTS dict.
            messages: OpenAI-format message list.
            max_tokens: Override default max_tokens.
            use_cache: Whether to check/update the response cache.

        Returns:
            Response text, or empty string on failure.
        """
        cfg = self._get_config(endpoint_name)
        openai_client = self._get_openai_client(endpoint_name)
        model = cfg.model
        max_tokens_val = max_tokens or cfg.max_tokens

        # Cache check
        ck = _cache_key(model, messages)
        cache_file = os.path.join(CACHE_DIR, f"{ck}.json")
        if use_cache and os.path.exists(cache_file):
            try:
                with open(cache_file, "r") as f:
                    cached = json.load(f)
                return cached["content"]
            except Exception:
                pass

        t_start = time.time()

        try:
            response = openai_client.chat.completions.create(
                model=model,
                messages=messages,
                stream=False,
                timeout=cfg.timeout,
                max_tokens=max_tokens_val,
            )
        except Exception as e:
            elapsed = time.time() - t_start
            print(f"  [LLM ERROR] {endpoint_name}: {e} ({elapsed:.1f}s)")
            return ""

        elapsed = time.time() - t_start

        # Extract token usage
        try:
            tokens_in = response.usage.prompt_tokens or 0
            tokens_out = response.usage.completion_tokens or 0
        except AttributeError:
            content = response.choices[0].message.content or ""
            tokens_in = 0
            tokens_out = max(1, len(content) // 3)

        content = response.choices[0].message.content or ""
        self.cost_tracker.add(tokens_in, tokens_out)

        # Cache write
        if use_cache and content:
            try:
                with open(cache_file, "w") as f:
                    json.dump({"content": content}, f)
            except Exception:
                pass

        return content

    def reset_tracker(self) -> None:
        self.cost_tracker.reset()

    @property
    def total_cost(self) -> float:
        return self.cost_tracker.total_cost

    def cost_summary(self) -> dict:
        return self.cost_tracker.summary()


# Module-level singleton
_llm_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client
