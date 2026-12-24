import torch
input_tensor = torch.tensor([[5.0, -1.0], [-1.0, 3.0]], dtype=torch.float64, requires_grad=True)
result = torch.min(input_tensor)
assert result.item() == -1.0
assert result.dtype == torch.float64
result.backward()
expected_grad = torch.tensor([[0.0, 0.5], [0.5, 0.0]], dtype=torch.float64)
assert torch.equal(input_tensor.grad, expected_grad)
assert input_tensor.grad.sum().item() == 1.0
assert result.shape == torch.Size([])
assert torch.min(torch.tensor([[7.0, 2.0], [9.0, 4.0]])).item() == 2.0
assert torch.isfinite(input_tensor.grad).all()
