import torch
input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
dim = 1
keepdim = False
result = torch.nanmean(input_data, dim=dim, keepdim=keepdim, dtype=torch.float32)
expected = torch.tensor([2.0, 4.5], dtype=torch.float32)
assert torch.allclose(result, expected, equal_nan=True)
print("result:", result)
print("shape:", result.shape)
print("dtype:", result.dtype)
assert result.dim() == 1
assert result.size(0) == 2
assert result.dtype == torch.float32
print("input shape:", input_data.shape)
print("input dtype:", input_data.dtype)
print("dim:", dim)
print("keepdim:", keepdim)
print("nanmean computed over dim=1")
print("values are finite:", torch.isfinite(result).all().item())
print("program1 complete")
print("done")
