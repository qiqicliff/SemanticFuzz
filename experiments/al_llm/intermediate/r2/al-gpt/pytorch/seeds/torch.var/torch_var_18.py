import torch
input_data = torch.tensor([1.0, 3.0, 5.0, 7.0])
result = torch.var(input_data, dim=0, correction=1, keepdim=False)
expected = torch.tensor(20.0 / 3)
assert torch.allclose(result, expected)
assert result.shape == ()
assert result.dtype == input_data.dtype
assert result.item() > 0
assert torch.isfinite(result)
assert torch.allclose(result, torch.var(input_data, correction=1))
mean = input_data.mean()
manual = ((input_data - mean) ** 2).sum() / 3
assert torch.allclose(result, manual)
assert torch.allclose(torch.var(input_data, dim=0, correction=0), torch.tensor(5.0))
assert torch.equal(torch.var(input_data, dim=0, correction=1), result)
assert result.device == input_data.device
assert result.numel() == 1
assert not result.requires_grad
assert torch.allclose(result.sqrt(), torch.tensor((20.0 / 3) ** 0.5))
assert torch.allclose(result * 3, torch.tensor(20.0))
