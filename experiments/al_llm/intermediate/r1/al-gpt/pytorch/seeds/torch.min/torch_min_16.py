import torch
input_tensor = torch.tensor([3.0, 1.0, 4.0, 2.0], requires_grad=True)
result = torch.min(input_tensor)
assert result.shape == torch.Size([])
assert result.item() == 1.0
result.backward()
expected_grad = torch.tensor([0.0, 1.0, 0.0, 0.0])
assert torch.equal(input_tensor.grad, expected_grad)
assert torch.isfinite(input_tensor.grad).all()
assert input_tensor.grad.sum().item() == 1.0
second_result = torch.min(torch.tensor([8.0, -2.0, 5.0]))
assert second_result.item() == -2.0
assert second_result.ndim == 0
assert result.dtype == torch.float32
