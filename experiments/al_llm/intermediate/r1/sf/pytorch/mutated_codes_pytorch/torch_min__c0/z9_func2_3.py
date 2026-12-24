import torch

tensor = torch.tensor([3.0, 1.0, 4.0, 2.0], requires_grad=True)

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        min_val, min_idx = torch.min(tensor, dim=0, keepdim=False)
except Exception:
    pass

try:
    min_val2, min_idx2 = torch.min(tensor, dim=0, keepdim=False)
except Exception:
    pass

assert min_val2.shape == ()
assert min_idx2.shape == ()
assert min_val2.dtype == torch.float32
assert min_idx2.dtype == torch.int64
