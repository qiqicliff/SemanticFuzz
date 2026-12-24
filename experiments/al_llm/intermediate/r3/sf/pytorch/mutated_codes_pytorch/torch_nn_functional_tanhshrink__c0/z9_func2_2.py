import torch
import torch.nn.functional as F
import tempfile
import os

input_data = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32)
with tempfile.NamedTemporaryFile() as tmp:
    try:
        torch.save(input_data, tmp.name)
        loaded_data = torch.load(tmp.name)
        output = F.tanhshrink(loaded_data)
    except Exception:
        pass
