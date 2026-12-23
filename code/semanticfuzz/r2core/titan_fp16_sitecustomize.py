"""TitanFuzz 可选 fp16 模型加载 shim（由 r2 复制到 run/fp16_runner）。

用法：设置 TITANFUZZ_FP16=1 并把本文件所在目录加入 PYTHONPATH；Python 启动时
自动 import sitecustomize，从而让 SpanLM 的 AutoModelForCausalLM.from_pretrained
默认带 torch_dtype=float16。不修改 2024/TitanFuzz 原仓库文件。
"""

import os

if os.environ.get("TITANFUZZ_FP16") == "1":
    try:
        import torch
        from transformers import AutoModelForCausalLM

        _orig = AutoModelForCausalLM.from_pretrained

        def _from_pretrained(*args, **kwargs):
            kwargs.setdefault("torch_dtype", torch.float16)
            return _orig(*args, **kwargs)

        AutoModelForCausalLM.from_pretrained = _from_pretrained
    except Exception:
        pass
