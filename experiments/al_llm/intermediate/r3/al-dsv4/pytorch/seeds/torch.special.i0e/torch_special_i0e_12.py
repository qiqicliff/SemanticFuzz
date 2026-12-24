import torch
input_data = torch.tensor([0.0, 1.0, -1.0, 2.5])
result = torch.special.i0e(input_data)
print("result:", result)
print("shape:", result.shape)
print("dtype:", result.dtype)
assert result.shape == input_data.shape
assert torch.isnan(result).sum() == 0
print("ok")
