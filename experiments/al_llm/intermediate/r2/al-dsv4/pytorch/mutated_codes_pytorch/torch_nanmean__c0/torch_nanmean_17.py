import torch
input_data = torch.tensor([[float('nan'), 2.0, 3.0], [4.0, float('nan'), 6.0]])
dim = 0
keepdim = True
out = torch.empty(1, 3, dtype=torch.float32)
result = torch.nanmean(input_data, dim=dim, keepdim=keepdim, dtype=torch.float32, out=out)
expected = torch.tensor([[4.0, 2.0, 4.5]], dtype=torch.float32)
assert torch.allclose(result, expected, equal_nan=True)
assert torch.allclose(out, expected, equal_nan=True)
print("result:", result)
print("shape:", result.shape)
print("keepdim:", keepdim)
print("out shape:", out.shape)
print("input shape:", input_data.shape)
print("column means computed")
assert result.shape == (1, 3)
assert result.dtype == torch.float32
assert torch.isfinite(result).all().item()
print("out dim:", out.dim())
print("program2 complete")
print("done")
