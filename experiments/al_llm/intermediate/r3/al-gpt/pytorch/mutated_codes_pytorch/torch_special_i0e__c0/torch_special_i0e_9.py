import torch
input_data = torch.linspace(-3.0, 3.0, 13, dtype=torch.float64)
result = torch.special.i0e(input_data)
reference = torch.special.i0(input_data) * torch.exp(-torch.abs(input_data))
assert result.dtype == torch.float64
assert result.shape == input_data.shape
assert torch.allclose(result, reference, rtol=1e-12, atol=1e-12)
assert torch.all(result > 0)
assert torch.all(result <= 1)
assert torch.allclose(result, result.flip(0))
print(result)
