import torch
input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
no_nan_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
dim = 1
keepdim = False
dtype = torch.float32
result = torch.nanmean(input_data, dim=dim, keepdim=keepdim, dtype=dtype)
expected = torch.tensor([2.0, 4.5])
assert result.dtype == dtype
assert result.shape == (2,)
assert torch.allclose(result, expected)
mean_result = torch.mean(no_nan_data, dim=dim, keepdim=keepdim, dtype=dtype)
nanmean_result = torch.nanmean(no_nan_data, dim=dim, keepdim=keepdim, dtype=dtype)
assert torch.allclose(mean_result, nanmean_result)
assert mean_result.dtype == dtype
assert nanmean_result.dtype == dtype
assert mean_result.shape == (2,)
print("nanmean result:", result)
print("mean equivalence:", nanmean_result)
print("mean shape:", mean_result.shape)
print("test 1 passed")
