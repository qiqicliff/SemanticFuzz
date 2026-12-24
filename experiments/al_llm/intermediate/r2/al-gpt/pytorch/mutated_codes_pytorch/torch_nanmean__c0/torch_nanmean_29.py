import torch
values = torch.tensor([[float("nan"), 2.0, 6.0],
                       [8.0, float("nan"), 4.0]])
result = torch.nanmean(values, dim=0, keepdim=True, dtype=torch.float64)
expected = torch.tensor([[8.0, 2.0, 5.0]], dtype=torch.float64)
assert result.dtype == torch.float64
assert result.shape == torch.Size([1, 3])
assert torch.allclose(result, expected)
assert result.size(0) == 1
assert result.size(1) == values.size(1)
assert result[0, 0].item() == 8.0
assert result[0, 1].item() == 2.0
assert result[0, 2].item() == 5.0
print("input shape:", tuple(values.shape))
print("keepdim result shape:", tuple(result.shape))
print("result:", result)
print("nanmean keepdim passed")
