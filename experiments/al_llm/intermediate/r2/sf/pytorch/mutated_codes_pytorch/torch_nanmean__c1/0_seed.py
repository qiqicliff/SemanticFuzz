import torch

# 测试无 NaN 情况：应与 torch.mean 行为一致
input_no_nan = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
result_nanmean = torch.nanmean(input_no_nan, dim=1, keepdim=False, dtype=torch.float32)
result_mean = torch.mean(input_no_nan, dim=1, dtype=torch.float32)
assert result_nanmean.shape == result_mean.shape
assert result_nanmean.dtype == result_mean.dtype
assert torch.allclose(result_nanmean, result_mean)

# 测试含 NaN 情况：忽略 NaN 并计算均值
input_with_nan = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_with_nan, dim=1, keepdim=False, dtype=torch.float32)
assert result.shape == torch.Size([2])
assert result.dtype == torch.float32
assert not torch.isnan(result).any()

# 测试 keepdim=True
result_keepdim = torch.nanmean(input_with_nan, dim=1, keepdim=True, dtype=torch.float32)
assert result_keepdim.shape == torch.Size([2, 1])

# 测试 out 参数
out_tensor = torch.empty(2, dtype=torch.float32)
torch.nanmean(input_with_nan, dim=1, keepdim=False, out=out_tensor)
assert out_tensor.shape == torch.Size([2])
assert out_tensor.dtype == torch.float32

# 测试无 dim 参数（全局均值）
result_global = torch.nanmean(input_with_nan, dtype=torch.float32)
assert result_global.shape == torch.Size([])
assert not torch.isnan(result_global)