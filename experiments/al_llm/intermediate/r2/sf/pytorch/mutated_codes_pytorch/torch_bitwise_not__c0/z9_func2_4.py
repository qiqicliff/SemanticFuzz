import torch

input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)

try:
    result1 = torch.bitwise_not(input_tensor)
except Exception:
    pass

try:
    out_tensor = torch.empty_like(input_tensor)
    torch.bitwise_not(input_tensor, out=out_tensor)
except Exception:
    pass
