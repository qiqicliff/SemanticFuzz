import torch
values = [[-3.0, 0.0, 3.0], [3.0, 6.0, 9.0]]
input_data = torch.tensor(values)
result = torch.var(input_data, dim=0, correction=1, keepdim=False)
expected = torch.tensor([18.0, 18.0, 18.0])
assert torch.allclose(result, expected)
assert result.shape == (3,)
assert result.dtype == torch.float32
assert torch.isfinite(result).all()
assert torch.all(result >= 0)
assert torch.equal(input_data, torch.tensor(values))
assert torch.allclose(torch.var(input_data, dim=0, correction=0), torch.tensor([9.0, 9.0, 9.0]))
assert torch.allclose(torch.var(input_data, dim=0, correction=2), torch.tensor([36.0, 36.0, 36.0]))
assert torch.allclose(torch.var(input_data, dim=1), torch.tensor([9.0, 9.0]))
assert torch.var(input_data, dim=0, keepdim=True).shape == (1, 3)
assert torch.var(input_data, dim=1, keepdim=True).shape == (2, 1)
assert torch.allclose(torch.var(input_data, dim=0, correction=1), result)
assert result.device == input_data.device
assert result.numel() == 3
