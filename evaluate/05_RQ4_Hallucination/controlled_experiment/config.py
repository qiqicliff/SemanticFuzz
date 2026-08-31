"""
Controlled hallucination experiment — configuration.

Design: matched comparison between semantic-guided (SemanticFuzz) generation and
non-semantic / zero-shot baselines, addressing the reviewer's demand for a control
condition that isolates the effect of semantic guidance on LLM hallucination.

Key matching criteria (same across conditions):
  - same target APIs            (the 100-API sample, seed 42)
  - same generation model       (deepseek-v4-flash-0731)
  - same decoding settings      (temperature=0.7, max_tokens, per-call seed protocol)
  - same number of generations  (K programs per API, matched across conditions)
  - same randomization protocol (deterministic seed lattice)
"""

import os

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
NEW0823_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(NEW0823_DIR, "data")
RESULT_DIR = os.path.join(NEW0823_DIR, "results")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

SF_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# SF_ROOT = .../SF

HELP_FILES = {
    "pt": os.path.join(NEW0823_DIR, "data", "clean", "pt_help.jsonl"),
    "tf": os.path.join(NEW0823_DIR, "data", "clean", "tf_help.jsonl"),
    "oneflow": os.path.join(NEW0823_DIR, "data", "clean", "oneflow_help.jsonl"),
    "paddle": os.path.join(NEW0823_DIR, "data", "clean", "paddle_help.jsonl"),
}

# Python interpreter used to EXECUTE generated programs (must import torch / tf).
EXEC_PYTHON = os.path.expanduser("~/.conda/envs/FreeFuzz/bin/python")

# ----------------------------------------------------------------------------
# LLM endpoints (reuse the project's OpenAI-compatible endpoint)
# ----------------------------------------------------------------------------
API_KEY = "sk-EWQbljLvEHkStqPW46978103Fd2b4bF6959aE0F85eB0C6Ab"
BASE_URL = "http://192.168.131.35:30000/v1"

# Code generation model (matched across conditions).
# The paper's RQ4 uses a small coder model (Qwen2.5-Coder-7B); the endpoint does
# not host that exact model, so we use the smallest available generation model as
# a proxy ("deepseek-v4-flash-0731") to test whether a weaker generator benefits
# more from semantic structuring.
GEN_MODEL = "deepseek-v4-flash-0731"
# Extraction model (semantic decomposition — SemanticFuzz condition only).
EXTRACT_MODEL = "qwen3-next-80b-a3b-instruct"

# Classification annotators (blinded — never see the condition label).
# Annotator A: coder model.  Annotator B: reasoning model (independent prompt).
ANNOTATOR_A_MODEL = "qwen3-coder-next"
ANNOTATOR_B_MODEL = "qwen3-next-80b-a3b-instruct"

# ----------------------------------------------------------------------------
# Decoding settings (identical across conditions)
# ----------------------------------------------------------------------------
TEMPERATURE = 0.7          # non-zero so control programs are distinct + variance measurable
MAX_TOKENS_GEN = 1024
MAX_TOKENS_CLASSIFY = 256
MAX_TOKENS_EXTRACT = 4096
TIMEOUT = 60

# Seed lattice: run r uses base seed (BASE_SEED + r); within a run the k-th
# generation of an API uses seed (base_seed + gen_idx). Deterministic + auditable.
BASE_SEED = 42
N_RUNS = 5                 # replicate runs for per-run variance / SEM / CI
RUN_SEEDS = [BASE_SEED + r for r in range(N_RUNS)]

# ----------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------
N_APIS = 100               # full controlled comparison uses all 100 sampled APIs
SUBSET_Z = 30              # zero-shot condition evaluated on a 30-API subset (cost)
API_SEED = 42              # API sampling seed (matches original hallucination study)

# ----------------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------------
EXEC_TIMEOUT = 10          # seconds per program
MAX_WORKERS = 6            # concurrency for LLM calls / execution

# ----------------------------------------------------------------------------
# Hallucination taxonomy (code generation) — single-label root-cause
# ----------------------------------------------------------------------------
# Ordered by priority: when a program exhibits >1 category, the first matching
# category in this list is assigned as the proximal cause of failure.
HALLUCINATION_CATEGORIES = [
    "Version Drift",            # uses API/path/param changed or removed between versions
    "Invalid API Assumption",   # assumes non-existent param / return type / behavior
    "Semantic Mismatch",        # logic contradicts intended semantics (wrong types/function)
    "Non-existent Constraint",  # obeys a fabricated constraint not present in reality
    "Improper Prompt",          # ignores explicit prompt instruction (e.g. not calling API)
]
NON_HALLUCINATION = "Non-hallucination"

# Priority order for deterministic multi-category resolution.
CATEGORY_PRIORITY = HALLUCINATION_CATEGORIES + [NON_HALLUCINATION]

LIB_IMPORT = {
    "pt": "import torch",
    "tf": "import tensorflow as tf",
    "oneflow": "import oneflow as flow",
    "paddle": "import paddle",
}
