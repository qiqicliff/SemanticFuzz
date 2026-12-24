import torch

input_data = torch.tensor([0.0, 1.0, -1.0, 2.5, 10.0, -5.0])

try:
    input_half = input_data.half()
    result = torch.special.i0e(input_half)
except Exception:
    pass
