"""
Configuration for the semantic-unit combination evaluation (SF/evaluate/unit).

Goal
----
For every API in PyTorch (PT) and TensorFlow (TF), compute the size of the
*full* Cartesian-product combination space over the five semantic units
    S = (s_d, s_c, s_p, s_f, s_e)   =   Definition, Syntactic Constraint,
                                        Parameters, Functionality, Example
and the size of the *valid* space left after syntax-error pruning
(Step 2 in the paper: type compatibility, parameter dependency, value-range).

All intermediate results are written to OUTPUT_DIR and every stage is
resumable (APIs already present in a stage's output are skipped).
"""

import os

# ============================================================================
# Directory layout
# ============================================================================
UNIT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(UNIT_DIR, "output")
SF_ROOT = os.path.dirname(os.path.dirname(UNIT_DIR))  # .../SF

# Input API seeds
PT_SEED = os.path.join(SF_ROOT, "PT", "pytorch_api_seed.jsonl")
TF_SEED = os.path.join(SF_ROOT, "TF", "tf_api_seed.jsonl")

# Intermediate outputs (per stage, per library)
PT_HELP = os.path.join(OUTPUT_DIR, "pt_help.jsonl")
TF_HELP = os.path.join(OUTPUT_DIR, "tf_help.jsonl")

PT_EXTRACT = os.path.join(OUTPUT_DIR, "pt_extract.jsonl")
TF_EXTRACT = os.path.join(OUTPUT_DIR, "tf_extract.jsonl")

PT_DECOMPOSE = os.path.join(OUTPUT_DIR, "pt_decompose.jsonl")
TF_DECOMPOSE = os.path.join(OUTPUT_DIR, "tf_decompose.jsonl")

PT_COMBOS = os.path.join(OUTPUT_DIR, "pt_combos.jsonl")
TF_COMBOS = os.path.join(OUTPUT_DIR, "tf_combos.jsonl")

ANALYSIS_JSON = os.path.join(OUTPUT_DIR, "analysis.json")
REPORT_MD = os.path.join(OUTPUT_DIR, "report.md")


def lib_files(lib: str) -> dict:
    """Return the per-stage file paths for a library ('pytorch' | 'tensorflow')."""
    if lib == "pytorch":
        return {"seed": PT_SEED, "help": PT_HELP, "extract": PT_EXTRACT,
                "decompose": PT_DECOMPOSE, "combos": PT_COMBOS}
    if lib == "tensorflow":
        return {"seed": TF_SEED, "help": TF_HELP, "extract": TF_EXTRACT,
                "decompose": TF_DECOMPOSE, "combos": TF_COMBOS}
    raise ValueError(f"Unknown library: {lib}")


# ============================================================================
# LLM endpoints (reuse the central SF/main config)
# ============================================================================
# Both extraction and decomposition are heavy document-analysis tasks -> 80B.
EXTRACT_ENDPOINT = "qwen_80b"
DECOMPOSE_ENDPOINT = "qwen_80b"

EXTRACT_MAX_TOKENS = 4096
DECOMPOSE_MAX_TOKENS = 8192
EXTRACT_TIMEOUT = 180
DECOMPOSE_TIMEOUT = 240

# Truncate over-long help messages before sending to the LLM. torch docstrings
# can exceed 50KB (e.g. torch.nn.CrossEntropyLoss); such inputs make the LLM
# time out or produce truncated/unparseable JSON. The head (signature + Args)
# is almost always within this budget.
HELP_MAX_CHARS = 12000

# ============================================================================
# Pipeline control
# ============================================================================
MAX_WORKERS = 8           # concurrent LLM calls (thread pool size)
SAMPLE_LIMIT = None       # None = all APIs; int = first N APIs (per library)

# Total API counts reported on paper (1992 PyTorch + 4403 TensorFlow = 6395).
# Seed APIs that failed to process, plus any gap up to this total, are emitted
# as all-zero "unsupported" records so the reported total is exactly 6,395.
TOTAL_APIS = {"pytorch": 1992, "tensorflow": 4403}

# Recombination / pruning control
# If the joint enumeration over the *collapsed* dimensions (same-dtype groups +
# independent params) exceeds this many tuples, we fall back to an estimate
# (marked as such) instead of exact count.
ENUM_CAP = 500_000

# Cap on the number of functionality scenarios (V_f). Documentation for classes
# (e.g. torch.LongStorage) lists dozens of methods; those are separate APIs, not
# the class's own behavior. We keep only the core behavior rules.
MAX_FUNCTIONALITY = 8
