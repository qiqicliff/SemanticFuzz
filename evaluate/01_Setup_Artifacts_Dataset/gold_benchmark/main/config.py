"""
Centralized configuration for the SF pipeline.

All paths, API keys, model settings, pricing, and tuning parameters
are managed here. Environment variables can override defaults.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Optional

# ============================================================================
# Project root & directory layout
# ============================================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.path.join(PROJECT_ROOT, "output")
LOG_DIR = os.path.join(WORK_DIR, "logs")
RESULT_DIR = os.path.join(WORK_DIR, "results")

# Input: CSV listing APIs (column 1 = API fully-qualified name)
DEFAULT_API_CSV = os.path.join(
    os.path.dirname(PROJECT_ROOT), "oneflow", "oneflow_api_list_html.csv"
)

# ============================================================================
# LLM endpoints & authentication
# ============================================================================
@dataclass
class LLMEndpoint:
    """Configuration for one LLM endpoint."""
    name: str
    api_key: str
    base_url: str
    model: str
    timeout: int = 30
    max_retries: int = 1
    max_tokens: int = 2048


# Endpoint definitions — all use 192.168.131.35:30000
# Two models available:
#   qwen3-next-80b-a3b-instruct  →  analysis, reasoning, parameter extraction
#   qwen3-coder-next             →  code generation, repair, structured output
ENDPOINTS = {
    # 80B general-purpose model — best for complex doc analysis & reasoning
    "qwen_80b": LLMEndpoint(
        name="qwen_80b",
        api_key="sk-EWQbljLvEHkStqPW46978103Fd2b4bF6959aE0F85eB0C6Ab",
        base_url="http://192.168.131.35:30000/v1",
        model="qwen3-next-80b-a3b-instruct",
        timeout=60,
    ),
    # Coder model instance A — code generation
    "qwen_coder_a": LLMEndpoint(
        name="qwen_coder_a",
        api_key="sk-EWQbljLvEHkStqPW46978103Fd2b4bF6959aE0F85eB0C6Ab",
        base_url="http://192.168.131.35:30000/v1",
        model="qwen3-coder-next",
        timeout=60,
    ),
    # Coder model instance B — code repair (separate to share load)
    "qwen_coder_b": LLMEndpoint(
        name="qwen_coder_b",
        api_key="sk-EWQbljLvEHkStqPW46978103Fd2b4bF6959aE0F85eB0C6Ab",
        base_url="http://192.168.131.35:30000/v1",
        model="qwen3-coder-next",
        timeout=60,
    ),
}

# Role → endpoint mapping for each pipeline step
# Step 2: partition generation
#   80B is ideal for parameter constraint extraction (deep doc understanding)
STEP2_ACTIVE_PARAM_ENDPOINT = "qwen_80b"
#   Coder model for structured JSON output (api interaction semantics)
STEP2_FUNC_PART_ENDPOINT = "qwen_coder_a"
#   Coder model for initial test code skeleton
STEP2_INIT_CODE_ENDPOINT = "qwen_coder_a"
#   Coder model for code repair
STEP2_REPAIR_ENDPOINT = "qwen_coder_b"

# Step 3: fuzz code generation — coder model
STEP3_CODE_GEN_ENDPOINT = "qwen_coder_a"

# ============================================================================
# Token pricing (OpenAI GPT-4o standard as reference)
# ============================================================================
PRICING_PER_1M_INPUT = 2.50    # USD per 1M input tokens
PRICING_PER_1M_OUTPUT = 10.00  # USD per 1M output tokens

# ============================================================================
# Step 1: Help message collection
# ============================================================================
STEP1_MIN_HELP_LENGTH = 300   # minimum help message length to keep

# ============================================================================
# Step 2: Partition generation
# ============================================================================
STEP2_BUFFER_SIZE = 50         # batch write buffer size
STEP2_FLUSH_INTERVAL = 60      # force flush interval (seconds)
STEP2_MAX_WORKERS = 5          # thread pool size
STEP2_TASK_TIMEOUT = 180       # per-API timeout (seconds)
STEP2_ENABLE_BLOOM = True      # use bloom filter for dedup (large sets)

# ============================================================================
# Step 3: Fuzz code generation
# ============================================================================
STEP3_MAX_WORKERS = 5          # concurrent LLM calls per API
STEP3_API_LEVEL_WORKERS = 3    # concurrent API-level processing

# ============================================================================
# Resource monitoring
# ============================================================================
MONITOR_INTERVAL = 5.0         # seconds between resource checks
MEMORY_WARNING_THRESHOLD_MB = 0.85  # fraction of total memory before warning
CPU_WARNING_THRESHOLD = 0.90   # fraction of CPU usage before warning

# ============================================================================
# Pipeline control
# ============================================================================
MAX_APIS = None                 # limit number of APIs (None = all)
SKIP_EXISTING = True            # skip APIs with existing output


def ensure_directories():
    """Create all required output directories."""
    for d in [WORK_DIR, LOG_DIR, RESULT_DIR]:
        os.makedirs(d, exist_ok=True)


def get_lib_name() -> str:
    """Infer library name from context (oneflow by default)."""
    return os.environ.get("SF_LIB_NAME", "oneflow")
