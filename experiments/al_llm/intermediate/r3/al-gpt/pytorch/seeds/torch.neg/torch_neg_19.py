import torch
x = torch.tensor([[1.5, -2.0, 0.0]])
out = torch.empty_like(x)
result = torch.neg(x, out=out)
assert result is out
assert torch.equal(out, torch.tensor([[-1.5, 2.0, 0.0]]))
assert out.shape == x.shape
assert out.dtype == x.dtype
assert torch.equal(x, torch.tensor([[1.5, -2.0, 0.0]]))
