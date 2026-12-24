import torch
base = torch.tensor([1.0, 4.0, -2.0, 6.0, -2.0, 0.0], requires_grad=True)
view = base[::2]
result = torch.min(view)
assert result.item() == -2.0
assert view.is_contiguous() is False
result.backward()
expected_grad = torch.tensor([0.0, 0.0, 0.5, 0.0, 0.5, 0.0])
assert torch.equal(base.grad, expected_grad)
assert base.grad.sum().item() == 1.0
assert torch.min(view.detach()).item() == -2.0
assert result.ndim == 0
assert base.grad[1].item() == 0.0
