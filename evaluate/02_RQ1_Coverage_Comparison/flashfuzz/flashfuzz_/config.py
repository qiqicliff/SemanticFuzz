"""
Centralized configuration for flashfuzz_ — the coverage-guided Python test-code
evolution framework.

All paths, API keys, model settings, and tuning parameters are managed here.
The LLM endpoint configuration mirrors the SF pipeline pattern.
"""

import os
from dataclasses import dataclass

# ============================================================================
# Project root & directory layout
# ============================================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(PROJECT_ROOT, "result")  # Main output directory
PT_DIR = os.path.join(RESULT_DIR, "PT")            # PyTorch test code output
TF_DIR = os.path.join(RESULT_DIR, "TF")            # TensorFlow test code output
CACHE_DIR = os.path.join(PROJECT_ROOT, ".cache")   # LLM response cache
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")       # Run logs

# SF seed files (JSONL format) — SF is at /home/zhourongkui/work/2025/SF
SF_ROOT = os.path.join(os.path.dirname(os.path.dirname(PROJECT_ROOT)), "SF")
TORCH_SEED_FILE = os.path.join(SF_ROOT, "PT", "pytorch_api_seed.jsonl")
TF_SEED_FILE = os.path.join(SF_ROOT, "TF", "tf_api_seed.jsonl")

# ============================================================================
# API lists
# ============================================================================
TORCH_API_LIST = os.path.join(PROJECT_ROOT, "api_list", "torch_demo.txt")
TF_API_LIST = os.path.join(PROJECT_ROOT, "api_list", "tf_demo.txt")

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
    timeout: int = 60
    max_retries: int = 1
    max_tokens: int = 2048


ENDPOINTS = {
    # Coder model for test-code generation
    "qwen_coder": LLMEndpoint(
        name="qwen_coder",
        api_key="sk-EWQbljLvEHkStqPW46978103Fd2b4bF6959aE0F85eB0C6Ab",
        base_url="http://192.168.131.35:30000/v1",
        model="qwen3-coder-next",
        timeout=60,
        max_tokens=4096,
    ),
    # Analysis model for coverage criticism & feature extraction
    "qwen_80b": LLMEndpoint(
        name="qwen_80b",
        api_key="sk-EWQbljLvEHkStqPW46978103Fd2b4bF6959aE0F85eB0C6Ab",
        base_url="http://192.168.131.35:30000/v1",
        model="qwen3-next-80b-a3b-instruct",
        timeout=60,
        max_tokens=2048,
    ),
}

# Role → endpoint
GEN_ENDPOINT = "qwen_coder"      # code generation
CRITIC_ENDPOINT = "qwen_80b"     # coverage criticism, feature extraction

# ============================================================================
# Pricing (GPT-4o reference)
# ============================================================================
PRICING_PER_1M_INPUT = 2.50
PRICING_PER_1M_OUTPUT = 10.00

# ============================================================================
# Evolution parameters (FlashFuzz-style scheduling)
# ============================================================================
MAX_GENERATIONS = 3              # number of evolutionary generations per API
MAX_WORKERS = 5                  # concurrent API-level workers (increased for batch)
COVERAGE_THRESHOLD = 0.02        # minimum coverage gain to continue evolving
SEED_COUNT_PER_API = 1           # number of test variants per generation (1 for batch)
STAGNATION_LIMIT = 2             # consecutive gens with no improvement → stop
BATCH_LIMIT = None               # max APIs to process (None = all)
GEN1_MIN_SCORE = 0.55            # minimum gen0 composite score to trigger gen1

# ============================================================================
# Library availability (auto-detected)
# ============================================================================
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import tensorflow
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


def ensure_directories() -> None:
    """Create all required output directories."""
    for d in [RESULT_DIR, PT_DIR, TF_DIR, CACHE_DIR, LOG_DIR]:
        os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "api_list"), exist_ok=True)
