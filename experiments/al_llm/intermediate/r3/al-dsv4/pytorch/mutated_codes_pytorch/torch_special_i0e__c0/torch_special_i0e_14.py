import torch
input_data = torch.linspace(-3.0, 3.0, 7, dtype=torch.float64)
result = torch.special.i0e(input_data)
print(result)
print(result.dtype)
print(result.shape)
assert result.dtype == torch.float64
assert result.shape == (7,)
assert torch.all(result > 0)
print("double ok")
