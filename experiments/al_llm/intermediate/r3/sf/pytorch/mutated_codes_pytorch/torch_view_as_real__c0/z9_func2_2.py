import torch
import tempfile
import os

input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
output_tensor = torch.view_as_real(input_tensor)

with tempfile.NamedTemporaryFile() as tmp:
    try:
        torch.save(output_tensor, tmp.name)
    except Exception:
        pass
    try:
        loaded_tensor = torch.load(tmp.name)
    except Exception:
        pass
    try:
        final_output = torch.view_as_real(loaded_tensor)
    except Exception:
        pass
