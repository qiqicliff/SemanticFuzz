import torch
input_data = torch.tensor([[float('nan'), 2.0], [3.0, float('nan')], [5.0, 7.0]])
dim = 0
keepdim = True
dtype = torch.float64
assert input_data.shape == (3, 2)
result = torch.nanmean(input_data, dim=dim, keepdim=keepdim, dtype=dtype)
expected = torch.tensor([[4.0, 4.5]])
assert result.dtype == dtype
assert result.shape == (1, 2)
assert torch.allclose(result, expected)
out_tensor = torch.empty(1, 2, dtype=dtype)
torch.nanmean(input_data, dim=dim, keepdim=keepdim, dtype=dtype, out=out_tensor)
assert out_tensor.dtype == dtype
assert out_tensor.shape == (1, 2)
assert torch.allclose(out_tensor, expected)
print("result:", result)
print("out_tensor:", out_tensor)
print("shape:", result.shape)
print("input shape:", input_data.shape)
print("test 2 passed")
