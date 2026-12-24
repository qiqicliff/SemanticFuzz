import torch
input_data = torch.tensor([0.0, 10.0, 50.0, -100.0], dtype=torch.float32)
result = torch.special.i0e(input_data)
assert result.shape == input_data.shape
assert result.dtype == torch.float32
assert torch.isfinite(result).all()
assert torch.all(result > 0)
assert torch.all(result <= 1)
assert result[0].item() == 1.0
assert result[1] > result[2] > result[3]
print(result)
