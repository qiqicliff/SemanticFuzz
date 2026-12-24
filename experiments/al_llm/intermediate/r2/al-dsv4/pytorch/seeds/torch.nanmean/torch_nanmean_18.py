import torch
input_data = torch.tensor([[[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]], [[float('nan'), 2.0, 4.0], [6.0, float('nan'), 8.0]]])
dim = -1
keepdim = True
result = torch.nanmean(input_data, dim=dim, keepdim=keepdim, dtype=torch.float64)
expected = torch.tensor([[[2.0], [4.5]], [[3.0], [7.0]]], dtype=torch.float64)
assert torch.allclose(result, expected, equal_nan=True)
print("result:", result)
print("shape:", result.shape)
print("dtype:", result.dtype)
print("input shape:", input_data.shape)
assert result.shape == (2, 2, 1)
assert result.dtype == torch.float64
assert result.size(-1) == 1
print("last dimension reduced")
print("keepdim:", keepdim)
print("number of dims:", result.dim())
print("finite:", torch.isfinite(result).all().item())
print("mean over last dim")
print("program3 complete")
print("done")
