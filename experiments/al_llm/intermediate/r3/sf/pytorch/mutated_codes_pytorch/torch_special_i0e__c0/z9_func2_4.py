import torch

input_data = torch.tensor([0.0, 1.0, -1.0, 2.5, 10.0, -5.0])
output_tensor = torch.zeros_like(input_data)

try:
    result1 = torch.special.i0e(input_data)
except Exception:
    pass

try:
    torch.special.i0e(input_data, out=output_tensor)
except Exception:
    pass
