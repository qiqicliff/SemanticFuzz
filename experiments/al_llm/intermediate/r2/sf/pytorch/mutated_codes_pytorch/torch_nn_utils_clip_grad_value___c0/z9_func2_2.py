import torch
import torch.nn as nn
import tempfile
import os

params = [torch.randn(3, 3, requires_grad=True)]
for p in params:
    p.grad = torch.randn(3, 3) * 2.5

with tempfile.NamedTemporaryFile() as tmp:
    try:
        torch.save(params, tmp.name)
        loaded_params = torch.load(tmp.name)
        torch.nn.utils.clip_grad_value_(loaded_params, 1.0)
    except Exception:
        pass
