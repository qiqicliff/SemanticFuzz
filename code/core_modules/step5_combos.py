"""
Step 4+5 组合计数门面：evaluate_api（全组合 + 语法剪枝）与分解结果加载。

实际逻辑在 recombine.py / prune.py；本模块提供 run.py / partition.py
使用的稳定入口（与 evaluate/unit 的 step4+step5 组合等价）。
"""

from prune import (  # noqa: F401
    check_assignment,
    enumerate_valid_param_assignments,
    evaluate_api,
    valid_param_assignments,
)
from recombine import (  # noqa: F401
    cardinalities,
    collapse_dimensions,
    dedup_examples,
    dedup_functionality,
    full_count,
    iter_full_combinations,
    param_value_lists,
)


def load_decompose(decompose_path: str) -> dict:
    """按 api_name 加载分解结果。"""
    import json
    out = {}
    try:
        with open(decompose_path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    out[d["api_name"]] = d
                except json.JSONDecodeError:
                    pass
    except FileNotFoundError:
        pass
    return out
