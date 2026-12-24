import torch
values = torch.tensor([[float("nan"), float("nan")],
                       [3.0, 9.0],
                       [2.0, float("nan")]])
result = torch.nanmean(values, dim=1, keepdim=True, dtype=torch.float32)
assert result.dtype == torch.float32
assert result.shape == torch.Size([3, 1])
assert torch.isnan(result[0, 0])
assert result[1, 0].item() == 6.0
assert result[2, 0].item() == 2.0
assert result.size(1) == 1
assert result.size(0) == values.size(0)
finite_values = result[1:]
assert torch.allclose(finite_values, torch.tensor([[6.0], [2.0]]))
all_nan_count = torch.isnan(result).sum().item()
assert all_nan_count == 1
print("input shape:", tuple(values.shape))
print("result shape:", tuple(result.shape))
print("result:", result)
print("all-NaN slice handled:", torch.isnan(result[0, 0]).item())
print("nanmean all-NaN behavior passed")
