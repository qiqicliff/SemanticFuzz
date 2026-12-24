import torch
input_data = torch.tensor([0.0, 1.0, -1.0, 2.5], dtype=torch.float64)
result = torch.special.i0e(input_data)
assert result.shape == input_data.shape
assert result.dtype == input_data.dtype
assert torch.isfinite(result).all()
assert torch.all(result > 0)
assert torch.isclose(result[0], torch.tensor(1.0, dtype=result.dtype))
assert torch.isclose(result[1], result[2])
assert torch.all(result <= 1.0)
print(result)
