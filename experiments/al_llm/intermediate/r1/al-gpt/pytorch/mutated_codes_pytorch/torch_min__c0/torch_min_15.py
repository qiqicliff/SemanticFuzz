import torch
base = torch.tensor([[5.0, 2.0, 1.0, 8.0], [7.0, 1.0, 4.0, 6.0]], requires_grad=True)
view = base[:, 1:3]
assert not view.is_contiguous()
result = torch.min(view)
assert result.item() == 1.0
result.backward()
expected_grad = torch.tensor([[0.0, 0.0, 0.5, 0.0], [0.0, 0.5, 0.0, 0.0]])
assert torch.equal(base.grad, expected_grad)
assert base.grad.sum().item() == 1.0
assert result.ndim == 0
assert torch.min(view.detach()).item() == result.item()
assert torch.isfinite(result).item()
