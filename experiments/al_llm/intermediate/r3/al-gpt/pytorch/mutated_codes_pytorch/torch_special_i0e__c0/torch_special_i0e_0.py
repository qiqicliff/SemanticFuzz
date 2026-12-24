import torch
input_data = torch.tensor([0.0, 1.0, -1.0, 2.5])
result = torch.special.i0e(input_data)
expected = torch.special.i0(input_data) * torch.exp(-torch.abs(input_data))
torch.testing.assert_close(result, expected)
assert result.shape == input_data.shape
assert torch.isfinite(result).all()
print(result)
