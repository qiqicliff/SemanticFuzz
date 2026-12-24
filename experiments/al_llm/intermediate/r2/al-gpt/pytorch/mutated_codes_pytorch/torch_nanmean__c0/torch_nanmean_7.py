import torch
input_data = torch.tensor([
    [float("nan"), 2.0],
    [float("nan"), 6.0]
])
result = torch.nanmean(input_data)
expected = torch.tensor(4.0)
assert result.ndim == 0
assert torch.allclose(result, expected)
assert not torch.isnan(result)
all_nan = torch.tensor([[float("nan"), float("nan")]])
nan_result = torch.nanmean(all_nan)
assert torch.isnan(nan_result)
print(result.item())
print(nan_result.item())
print(result.dtype)
