import torch
input_data = torch.tensor([[2.0, 4.0], [6.0, 8.0], [10.0, 12.0]])
result = torch.var(input_data, dim=0, correction=1, keepdim=True)
expected = torch.tensor([[16.0, 16.0]])
assert torch.allclose(result, expected)
assert result.shape == (1, 2)
assert result.dtype == torch.float32
assert torch.all(result >= 0)
assert torch.isfinite(result).all()
assert torch.allclose(result.squeeze(0), torch.var(input_data, dim=0, correction=1, keepdim=False))
mean = input_data.mean(dim=0, keepdim=True)
manual = ((input_data - mean) ** 2).sum(dim=0, keepdim=True) / 2
assert torch.allclose(result, manual)
assert torch.allclose(torch.var(input_data, dim=0, correction=0), torch.tensor([32.0 / 3, 32.0 / 3]))
assert torch.equal(result, torch.var(input_data, dim=0, correction=1, keepdim=True))
assert result.device == input_data.device
assert result.numel() == 2
assert not result.requires_grad
assert torch.allclose(result.mean(), torch.tensor(16.0))
assert torch.allclose(result[0, 0], torch.tensor(16.0))
assert torch.allclose(result[0, 1], torch.tensor(16.0))
