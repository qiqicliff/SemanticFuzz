import torch
values = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
input_data = torch.tensor(values)
result = torch.var(input_data, dim=0, correction=1, keepdim=False)
expected = torch.tensor([4.5, 4.5, 4.5])
assert torch.allclose(result, expected)
assert result.shape == (3,)
assert result.dtype == input_data.dtype
assert torch.isfinite(result).all()
assert torch.all(result >= 0)
assert torch.equal(input_data, torch.tensor(values))
assert torch.allclose(torch.var(input_data, dim=0, correction=0), torch.tensor([2.25, 2.25, 2.25]))
assert torch.allclose(torch.var(input_data, dim=0, correction=2), torch.tensor([9.0, 9.0, 9.0]))
assert torch.allclose(torch.var(input_data, dim=1), torch.tensor([1.0, 1.0]))
assert torch.var(input_data, dim=0, keepdim=True).shape == (1, 3)
assert torch.var(input_data, dim=1, keepdim=True).shape == (2, 1)
assert torch.allclose(torch.var(input_data, dim=0, correction=1), result)
assert result.device == input_data.device
assert result.numel() == 3
