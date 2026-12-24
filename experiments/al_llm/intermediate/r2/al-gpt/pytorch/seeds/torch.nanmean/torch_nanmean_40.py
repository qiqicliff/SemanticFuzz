import torch
input_data = torch.tensor([[1.0, float("nan"), 3.0],
                           [4.0, 5.0, float("nan")]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
expected = torch.tensor([2.0, 4.5], dtype=torch.float32)
assert torch.allclose(result, expected)
print(result)
print(result.dtype)
print(result.shape)
print(torch.isnan(result).any().item())
row_means = result.tolist()
assert row_means[0] == 2.0
assert row_means[1] == 4.5
assert result.ndim == 1
assert result.numel() == 2
assert result.dtype == torch.float32
print("test_1_passed")
