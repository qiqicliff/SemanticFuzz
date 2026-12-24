import torch
input_tensor = torch.tensor([3.0, 1.0, 4.0, 2.0], requires_grad=True)
result = torch.min(input_tensor)
assert result.item() == 1.0
result.backward()
expected_grad = torch.tensor([0.0, 1.0, 0.0, 0.0])
assert torch.equal(input_tensor.grad, expected_grad)
assert input_tensor.grad.sum().item() == 1.0
assert input_tensor.grad.shape == input_tensor.shape
repeated = torch.min(input_tensor.detach())
assert repeated.item() == result.item()
assert result.ndim == 0
assert torch.isfinite(result).item()
assert input_tensor.grad[1].item() == 1.0
