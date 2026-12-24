import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
out = torch.empty(1, 3, dtype=torch.float32)
result = torch.nanmean(input_data, dim=0, keepdim=True, dtype=torch.float32, out=out)
expected = torch.tensor([[2.5, 5.0, 3.0]])
assert torch.allclose(result, expected)
assert result is out
print("input_data:")
print(input_data)
print("result with keepdim=True:")
print(result)
print("result shape:", result.shape)
print("out tensor:", out)
print("mean column 0:", result[0, 0].item())
print("mean column 1:", result[0, 1].item())
print("mean column 2:", result[0, 2].item())
print("done")
