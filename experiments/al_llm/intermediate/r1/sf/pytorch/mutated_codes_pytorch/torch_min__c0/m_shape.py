import torch

input_tensor = torch.tensor([[[3.0, 1.0, 4.0, 2.0]]], requires_grad=True)
min_val, min_idx = torch.min(input_tensor, dim=2, keepdim=False)
assert min_val.shape == (1, 1)
assert min_idx.shape == (1, 1)
assert min_val.dtype == torch.float32
assert min_idx.dtype == torch.int64
min_val.backward()
assert input_tensor.grad is not None
assert input_tensor.grad.shape == input_tensor.shape
