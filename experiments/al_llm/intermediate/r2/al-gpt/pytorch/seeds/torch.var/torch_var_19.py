import torch
input_data = torch.tensor([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0], [7.0, 14.0]])
result = torch.var(input_data, dim=1, correction=1, keepdim=False)
expected = torch.tensor([0.5, 4.5, 12.5, 24.5])
assert torch.allclose(result, expected)
assert result.shape == (4,)
assert result.dtype == input_data.dtype
assert torch.all(result > 0)
assert torch.isfinite(result).all()
assert torch.allclose(result, torch.var(input_data, dim=1, correction=1))
assert torch.allclose(result, torch.var(input_data, dim=1, correction=1, keepdim=True).squeeze(1))
mean = input_data.mean(dim=1, keepdim=True)
manual = ((input_data - mean) ** 2).sum(dim=1) / 1
assert torch.allclose(result, manual)
assert torch.allclose(torch.var(input_data, dim=1, correction=0), torch.tensor([0.25, 2.25, 6.25, 12.25]))
assert torch.equal(torch.var(input_data, dim=1, correction=1), result)
assert result.device == input_data.device
assert result.numel() == 4
assert not result.requires_grad
assert torch.allclose(result.sum(), torch.tensor(42.0))
