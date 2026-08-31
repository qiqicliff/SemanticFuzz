"""
Evaluation experiment configuration.
"""
import os

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
SEED_EV_DIR = os.path.join(EVAL_DIR, "seed_ev")
SEMANTIC_EV_DIR = os.path.join(EVAL_DIR, "semantic_ev")
SF_ROOT = os.path.dirname(EVAL_DIR)

# Libraries and their API files
LIBRARIES = {
    "oneflow": {
        "api_file": os.path.join(SF_ROOT, "oneflow", "oneflow_api_list_html.csv"),
        "format": "csv",
        "help_file": os.path.join(SF_ROOT, "main", "output", "oneflow_help.jsonl"),
    },
    "paddle": {
        "api_file": os.path.join(SF_ROOT, "paddle", "paddle_apis.txt"),
        "format": "txt",
        "help_file": os.path.join(SF_ROOT, "main", "output", "paddle_help.jsonl"),
    },
    "pytorch": {
        "api_file": os.path.join(SF_ROOT, "PT", "pytorch_api_seed.jsonl"),
        "format": "jsonl_seed",
    },
    "tensorflow": {
        "api_file": os.path.join(SF_ROOT, "TF", "tf_api_seed.jsonl"),
        "format": "jsonl_help",
    },
}

# Experiment settings
N_APIS = 100
N_REPEATS = 5
RANDOM_SEED_BASE = 42

# Unified output format fields
UNIFIED_FIELDS = ["api_name", "example", "constraints"]

# Fitness function: D + U - R
# D = max depth of dataflow graph
# U = number of unique library API calls
# R = number of repeated API calls with same inputs
