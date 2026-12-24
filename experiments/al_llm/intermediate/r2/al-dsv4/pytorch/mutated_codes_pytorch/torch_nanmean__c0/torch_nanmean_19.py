import torch
input_data = torch.tensor([[float('nan'), float('nan'), float('nan')], [2.0, 4.0, float('nan')]])
dim = 1
keepdim = False
result = torch.nanmean(input_data, dim=dim, keepdim=keepdim, dtype=torch.float32)
expected = torch.tensor([float('nan'), 3.0], dtype=torch.float32)
assert torch.allclose(result, expected, equal_nan=True)
print("result:", result)
print("shape:", result.shape)
print("dtype:", result.dtype)
print("input shape:", input_data.shape)
assert result.shape == (2,)
assert result.dtype == torch.float32
assert torch.isnan(result[0]).item()
assert torch.allclose(result[1], torch.tensor(3.0, dtype=torch.float32))
print("all-nan row handled")
print("first element is nan:", torch.isnan(result[0]).item())
print("second element:", result[1].item())
print("mean ignores nan values")
print("program4 complete")
print("done")
