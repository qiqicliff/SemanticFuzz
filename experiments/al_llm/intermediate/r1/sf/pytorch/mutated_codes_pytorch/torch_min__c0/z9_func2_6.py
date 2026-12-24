import torch

tensor = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
softmax_out = torch.softmax(tensor, dim=0)

try:
    min_val, min_idx = torch.min(softmax_out, dim=0, keepdim=False)
except Exception:
    pass

assert min_val.shape == ()
assert min_idx.shape == ()
assert min_val.dtype == torch.float32
assert min_idx.dtype == torch.int64
