import torch

input_data = torch.tensor([0.0, 1.0, -1.0, 2.5, 10.0, -5.0], dtype=torch.float32)

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        result = torch.special.i0e(input_data)
except Exception:
    pass
