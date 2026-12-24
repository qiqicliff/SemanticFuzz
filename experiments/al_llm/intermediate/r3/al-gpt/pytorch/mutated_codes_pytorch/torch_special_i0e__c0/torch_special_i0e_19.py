import torch
input_data = torch.tensor([-2.0, 0.0, 2.0], requires_grad=True)
result = torch.special.i0e(input_data)
loss = result.sum()
loss.backward()
assert input_data.grad is not None
assert result.shape == input_data.shape
assert torch.isfinite(result).all()
assert torch.isfinite(input_data.grad).all()
assert result[1].item() == 1.0
assert torch.allclose(result[0], result[2])
assert torch.all(result > 0)
