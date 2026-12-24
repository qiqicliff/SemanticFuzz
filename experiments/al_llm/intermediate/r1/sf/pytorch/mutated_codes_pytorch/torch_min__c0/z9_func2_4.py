import torch

tensor = torch.tensor([3.0, 1.0, 4.0, 2.0], requires_grad=True)

try:
    min_val, min_idx = torch.min(tensor, dim=0, keepdim=False)
except Exception:
    pass

try:
    out_val = torch.tensor(0.0)
    out_idx = torch.tensor(0, dtype=torch.int64)
    torch.min(tensor, dim=0, keepdim=False, out=(out_val, out_idx))
except Exception:
    pass

assert min_val.shape == ()
assert min_idx.shape == ()
assert min_val.dtype == torch.float32
assert min_idx.dtype == torch.int64
