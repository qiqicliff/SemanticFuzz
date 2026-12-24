import torch

input_data = torch.tensor([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
], dtype=torch.float64)
input_data[0, 1] = float("nan")
input_data[2, 2] = float("nan")

result = torch.nanmean(input_data, dim=0, keepdim=False, dtype=torch.float32)
expected = torch.tensor([4.0, 6.5, 4.5], dtype=torch.float32)

assert result.dtype == torch.float32
assert result.shape == torch.Size([3])
assert torch.allclose(result, expected, equal_nan=True)
assert input_data.dtype == torch.float64
print("input:", input_data)
print("result:", result)
print("result dtype:", result.dtype)
print("test passed")
