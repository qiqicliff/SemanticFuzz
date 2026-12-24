import torch

input_data = torch.tensor([[float('nan'), 2.0], [4.0, float('nan')], [6.0, 8.0]])
out_tensor = torch.empty(1, 2, dtype=torch.float32)
result = torch.nanmean(input_data, dim=0, keepdim=True, out=out_tensor)

print("Input tensor:")
print(input_data)
print("Result shape:")
print(result.shape)
print("Mean over dim=0 keepdim:")
print(result)

expected = torch.tensor([[5.0, 5.0]])
print("Expected:")
print(expected)

assert torch.allclose(result, expected)
assert result.data_ptr() == out_tensor.data_ptr()
assert result.shape == (1, 2)

print("nanmean dim=0 keepdim out test passed")
