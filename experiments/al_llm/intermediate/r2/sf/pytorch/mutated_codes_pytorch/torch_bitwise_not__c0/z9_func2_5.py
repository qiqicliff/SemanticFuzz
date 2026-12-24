import torch

a = torch.tensor([1, 2], dtype=torch.int32)
b = torch.tensor([3, 4], dtype=torch.int32)

try:
    cat_tensor = torch.cat([a, b], dim=0)
    reshaped = cat_tensor.reshape(2, 2)
    result = torch.bitwise_not(reshaped)
except Exception:
    pass
