import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
expected = torch.tensor([2.0, 4.5])
assert torch.allclose(result, expected)
assert result.shape == (2,)
assert result.dtype == torch.float32
print("input_data:", input_data)
print("nanmean result:", result)
print("expected:", expected)
print("dim=1, keepdim=False")
print("mean of row 0:", result[0].item())
print("mean of row 1:", result[1].item())
print("number of non-nan elements per row:", torch.sum(~torch.isnan(input_data), dim=1))
print("done")
