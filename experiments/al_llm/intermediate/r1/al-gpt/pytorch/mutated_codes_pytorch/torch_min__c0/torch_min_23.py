import torch
base = torch.tensor([[5.0, -3.0, 2.0], [8.0, 4.0, 1.0]], dtype=torch.float64)
view = base.t().requires_grad_()
assert not view.is_contiguous()
result = torch.min(view)
assert result.item() == -3.0
assert result.dtype == torch.float64
result.backward()
expected = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
assert torch.equal(view.grad, expected)
duplicate = torch.tensor([2.0, 2.0, 9.0], dtype=torch.float64, requires_grad=True)
duplicate_min = torch.min(duplicate)
assert duplicate_min.item() == 2.0
duplicate_min.backward()
assert torch.equal(duplicate.grad, torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64))
