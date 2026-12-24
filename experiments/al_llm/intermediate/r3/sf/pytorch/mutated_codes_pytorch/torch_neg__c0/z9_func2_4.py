import torch

input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2])
output_tensor = torch.zeros_like(input_tensor)

try:
    outplace_result = torch.neg(input_tensor)
except Exception:
    pass

try:
    inplace_result = torch.neg(input_tensor, out=output_tensor)
except Exception:
    pass
