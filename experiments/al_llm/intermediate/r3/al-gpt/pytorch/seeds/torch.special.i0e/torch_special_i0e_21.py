import torch
input_data = torch.linspace(-8.0, 8.0, steps=9, dtype=torch.float32)
result = torch.special.i0e(input_data)
expected = torch.special.i0e(-input_data)
assert result.shape == input_data.shape
assert torch.isfinite(result).all()
assert torch.allclose(result, expected)
assert torch.all(result > 0)
assert torch.isclose(result[4], torch.tensor(1.0))
assert result[4] == result.max()
print(result)
