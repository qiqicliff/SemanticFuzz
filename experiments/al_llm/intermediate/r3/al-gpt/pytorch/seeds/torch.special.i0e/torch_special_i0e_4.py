import torch
input_data = torch.tensor([0.0, 1.0, -1.0, 2.5])
result = torch.special.i0e(input_data)
assert result.shape == input_data.shape
assert result.dtype == input_data.dtype
assert torch.all(result > 0)
assert torch.isfinite(result).all()
assert torch.isclose(result[0], torch.tensor(1.0))
assert torch.isclose(result[1], torch.special.i0e(torch.tensor(1.0)))
print(result)
print("ok")
