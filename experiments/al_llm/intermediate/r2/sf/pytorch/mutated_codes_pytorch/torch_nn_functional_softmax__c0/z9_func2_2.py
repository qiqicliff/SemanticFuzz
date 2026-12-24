import torch
import torch.nn.functional as F
import tempfile
import os

input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)

try:
    output = F.softmax(input_data, dim=1)
except Exception:
    pass

with tempfile.NamedTemporaryFile() as tmp:
    try:
        torch.save(output, tmp.name)
        loaded = torch.load(tmp.name)
    except Exception:
        pass

try:
    output2 = F.softmax(loaded, dim=1)
except Exception:
    pass
