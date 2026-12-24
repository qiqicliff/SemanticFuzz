import torch

input_data = torch.tensor([[[1.0, float('nan')], [3.0, 4.0]], [[float('nan'), float('nan')], [5.0, 6.0]]])
result = torch.nanmean(input_data, dim=2, keepdim=True)

print("Input tensor shape:")
print(input_data.shape)
print("Input tensor:")
print(input_data)
print("Result shape:")
print(result.shape)
print("nanmean over last dim:")
print(result)

expected = torch.tensor([[[1.0], [3.5]], [[float('nan')], [5.5]]])
print(expected)

assert result.shape == expected.shape
assert torch.allclose(result, expected, equal_nan=True)
assert result.dtype == torch.float32

print("nanmean 3D keepdim test passed")
