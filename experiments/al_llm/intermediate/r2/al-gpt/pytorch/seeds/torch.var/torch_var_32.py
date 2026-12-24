import torch
values = [[2.0, 4.0], [6.0, 8.0], [10.0, 12.0]]
input_data = torch.tensor(values)
result = torch.var(input_data, dim=0, correction=1, keepdim=False)
expected = torch.tensor([16.0, 16.0])
assert torch.allclose(result, expected)
assert result.shape == (2,)
assert result.dtype == torch.float32
assert torch.isfinite(result).all()
assert torch.all(result > 0)
assert torch.equal(input_data, torch.tensor(values))
assert torch.allclose(torch.var(input_data, dim=0, correction=0), torch.tensor([32.0 / 3, 32.0 / 3]))
assert torch.allclose(torch.var(input_data, dim=0, correction=2), torch.tensor([32.0, 32.0]))
assert torch.allclose(torch.var(input_data, dim=1), torch.tensor([2.0, 2.0, 2.0]))
assert torch.var(input_data, dim=0, keepdim=True).shape == (1, 2)
assert torch.var(input_data, dim=1, keepdim=True).shape == (3, 1)
assert torch.allclose(torch.var(input_data, dim=0, correction=1), result)
assert result.device == input_data.device
assert result.numel() == 2
