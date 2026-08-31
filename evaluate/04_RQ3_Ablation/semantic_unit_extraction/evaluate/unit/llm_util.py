"""
LLM helpers: a thin wrapper over SF/main's LLM client with robust JSON parsing
and retry-on-parse-failure.

Reuses main.llm_client (endpoints, token tracking, cost accounting) so this
evaluation shares the same credentials and pricing as the rest of the pipeline.
"""

import json
import logging
import os
import re
import sys
from typing import Optional

# Make `main` importable regardless of the caller's working directory.
_SF_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SF_ROOT not in sys.path:
    sys.path.insert(0, _SF_ROOT)

from main.llm_client import get_llm_client  # noqa: E402

log = logging.getLogger("unit.llm")


def _strip_control(text: str) -> str:
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text)


def _strip_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def _remove_trailing_commas(text: str) -> str:
    """Remove commas immediately before a closing } or ] (a common LLM slip)."""
    return re.sub(r",(\s*[}\]])", r"\1", text)


_JSON_ESCAPE_CHARS = set('"\\/bfnrtu')


def _repair_invalid_escapes(text: str) -> str:
    """
    Fix invalid JSON escape sequences.

    DL docstrings are full of LaTeX backslashes (\\alpha, \\sum, \\cdot, \\ell,
    \\frac, ...). When an LLM copies them verbatim without doubling the
    backslash, sequences like ``\\a`` / ``\\s`` / ``\\c`` become invalid JSON
    escapes. Here we turn ``\\c`` -> ``\\\\c`` (literal backslash + char) for
    every backslash not followed by a valid JSON escape char, leaving already
    valid escapes (``\\n``, ``\\t``, ``\\\\``, ``\\"``, ...) untouched.
    """
    out = []
    i, n = 0, len(text)
    while i < n:
        if text[i] == "\\" and i + 1 < n:
            c = text[i + 1]
            if c in _JSON_ESCAPE_CHARS:
                out.append("\\" + c)
            else:
                out.append("\\\\" + c)
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def truncate_help(help_msg: str, max_chars: int) -> str:
    """Truncate an over-long help message (keeps the head: signature + params)."""
    if not help_msg or len(help_msg) <= max_chars:
        return help_msg
    return help_msg[:max_chars] + "\n\n...[文档过长，已截断]"


def _extract_json(raw: str) -> Optional[dict]:
    """Parse a possibly markdown-wrapped / slightly-malformed JSON string."""
    if not raw:
        return None
    cleaned = _strip_control(_strip_fences(raw))

    candidates = [cleaned]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start:end + 1])

    for cand in candidates:
        fixed = _repair_invalid_escapes(cand)
        for candidate in (fixed, _remove_trailing_commas(fixed)):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    return None


_RETRY_NUDGE = "只输出JSON对象本身，不要任何解释、不要markdown代码块、不要多余文字。"


def chat_json(
    endpoint: str,
    system: str,
    user_prompt: str,
    *,
    api_name: str = "",
    step: str = "",
    max_tokens: int = 4096,
    timeout: int = 120,
    temperature: float = 0.0,
    retries: int = 2,
) -> Optional[dict]:
    """
    Send a chat completion and return the response parsed as a JSON object.

    On a parse failure, retries with a stricter "output only JSON" nudge before
    giving up. temperature defaults to 0.0 for reproducibility (matches the
    paper's "Set the LLM temperature to 0 to eliminate randomness").

    Returns None only after all attempts fail, so callers can record a failure
    and move on.
    """
    llm = get_llm_client()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_prompt},
    ]

    for attempt in range(retries + 1):
        raw = llm.chat(
            endpoint, messages,
            timeout=timeout, max_tokens=max_tokens, temperature=temperature,
            step=step, api_name=api_name,
        )
        if raw and raw.strip():
            parsed = _extract_json(raw)
            if parsed is not None:
                return parsed
        if attempt < retries:
            log.warning("[%s] JSON parse failed for %s (attempt %d/%d), retrying",
                        step, api_name, attempt + 1, retries)
            messages.append({"role": "user", "content": _RETRY_NUDGE})

    log.warning("[%s] JSON parse failed for %s after %d attempts", step, api_name, retries + 1)
    return None
