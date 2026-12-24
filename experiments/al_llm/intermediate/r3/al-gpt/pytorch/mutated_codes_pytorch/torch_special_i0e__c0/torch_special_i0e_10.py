import torch
base = torch.tensor([[0.0, 0.5], [1.0, 2.0], [-1.0, -2.0]])
input_data = base.t()
result = torch.special.i0e(input_data)
assert input_data.shape == (2, 3)
assert result.shape == input_data.shape
assert torch.isfinite(result).all()
assert torch.allclose(result[0, 1], result[0, 2])
assert torch.allclose(result[1, 1], result[1, 2])
assert torch.all(result > 0)
print(result)
