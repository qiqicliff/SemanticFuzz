import torch

left = torch.tensor([-1000.0, -900.0, -800.0])
right = torch.tensor([-1001.0, -899.0, -801.0])
combined = torch.logaddexp(left, right)
assert torch.isfinite(combined).all()
assert combined.shape == left.shape
assert torch.all(combined >= torch.maximum(left, right))
assert torch.all(combined <= torch.maximum(left, right) + torch.log(torch.tensor(2.0)))
assert torch.allclose(torch.logaddexp(left, right), torch.logaddexp(right, left))
assert combined.dtype == torch.float32
assert combined.device == left.device
assert torch.all(combined[:2] > combined[2])
assert torch.allclose(combined[0], left[0] + torch.log1p(torch.exp(right[0] - left[0])))
assert torch.allclose(combined[1], right[1] + torch.log1p(torch.exp(left[1] - right[1])))
assert torch.isfinite(torch.exp(combined)).all()
assert torch.all(torch.exp(combined) > 0)
assert torch.all(combined < 0)
assert combined.numel() == 3
print(combined)
