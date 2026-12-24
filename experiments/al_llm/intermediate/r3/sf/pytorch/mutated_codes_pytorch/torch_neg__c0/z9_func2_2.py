import torch
import tempfile
import os

input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2])

try:
    output_tensor = torch.neg(input_tensor)
except Exception:
    pass

with tempfile.NamedTemporaryFile() as tmp:
    try:
        torch.save(output_tensor, tmp.name)
        loaded_tensor = torch.load(tmp.name)
    except Exception:
        pass

try:
    final_output = torch.neg(loaded_tensor)
except Exception:
    pass
