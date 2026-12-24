import torch
base = torch.tensor([[1.0, -1.0], [2.0, -2.0], [0.0, 0.0]])
input_data = base.transpose(0, 1)
result = torch.special.i0e(input_data)
assert result.shape == input_data.shape
assert result.dtype == input_data.dtype
assert torch.isfinite(result).all()
assert torch.all(result > 0)
assert torch.allclose(result[0], result[1])
assert torch.isclose(result[0, 2], torch.tensor(1.0))
print(result)
