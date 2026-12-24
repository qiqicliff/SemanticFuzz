import torch
import tempfile
import os

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
with tempfile.NamedTemporaryFile() as tmp:
    try:
        torch.save(L, tmp.name)
        loaded_L = torch.load(tmp.name)
        result = torch.cholesky_inverse(loaded_L)
    except Exception:
        pass
