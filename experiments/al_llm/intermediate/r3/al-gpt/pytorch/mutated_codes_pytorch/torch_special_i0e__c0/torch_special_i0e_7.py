import torch
base = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
input_data = base[::2]
result = torch.special.i0e(input_data)
assert input_data.shape == torch.Size([3])
assert result.shape == input_data.shape
assert result.dtype == torch.float64
assert torch.isfinite(result).all()
assert torch.all(result > 0)
assert torch.isclose(result[0], torch.tensor(1.0, dtype=torch.float64))
print(result)
print("noncontiguous test passed")
