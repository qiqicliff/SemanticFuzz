import torch
values = [[1.0, 5.0], [3.0, 9.0], [5.0, 13.0], [7.0, 17.0]]
input_data = torch.tensor(values)
result = torch.var(input_data, dim=0, correction=1, keepdim=False)
expected = torch.tensor([6.6666665, 26.666666])
assert torch.allclose(result, expected, atol=1e-5)
assert result.shape == (2,)
assert result.dtype == torch.float32
assert torch.isfinite(result).all()
assert torch.all(result > 0)
assert torch.equal(input_data, torch.tensor(values))
assert torch.allclose(torch.var(input_data, dim=0, correction=0), torch.tensor([5.0, 20.0]))
assert torch.allclose(torch.var(input_data, dim=0, correction=2), torch.tensor([10.0, 40.0]))
assert torch.allclose(torch.var(input_data, dim=1), torch.tensor([8.0, 18.0, 32.0, 50.0]))
assert torch.var(input_data, dim=0, keepdim=True).shape == (1, 2)
assert torch.var(input_data, dim=1, keepdim=True).shape == (4, 1)
assert torch.allclose(torch.var(input_data, dim=0, correction=1), result)
assert result.device == input_data.device
assert result.numel() == 2
