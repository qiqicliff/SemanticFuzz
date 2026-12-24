import torch
x = torch.tensor([3.0, 1.0, 4.0, 2.0], requires_grad=True)
result = torch.min(x)
assert result.shape == torch.Size([])
assert result.item() == 1.0
result.backward()
assert torch.equal(x.grad, torch.tensor([0.0, 1.0, 0.0, 0.0]))
y = torch.tensor([-2.0, 5.0, 0.0], requires_grad=True)
minimum = torch.min(y)
assert minimum.item() == -2.0
minimum.backward()
assert torch.equal(y.grad, torch.tensor([1.0, 0.0, 0.0]))
assert result.dtype == torch.float32
assert result.device.type == "cpu"
