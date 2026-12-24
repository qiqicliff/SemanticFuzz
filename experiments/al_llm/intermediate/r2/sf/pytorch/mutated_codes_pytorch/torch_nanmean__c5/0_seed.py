import torch

# 测试标准用法：dim=1, keepdim=False
input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
assert result.shape == (2,)
assert result.dtype == torch.float32

# 测试所有元素为 NaN 的维度
input_all_nan = torch.tensor([[float('nan'), float('nan')], [float('nan'), float('nan')]])
result_all_nan = torch.nanmean(input_all_nan, dim=1, keepdim=False)
assert torch.isnan(result_all_nan).all()

# 测试 keepdim=True
result_keepdim = torch.nanmean(input_data, dim=1, keepdim=True)
assert result_keepdim.shape == (2, 1)

# 测试无 dim 参数（全局均值）
result_global = torch.nanmean(input_data, dtype=torch.float32)
assert result_global.shape == ()
assert result_global.dtype == torch.float32

# 测试 out 参数
out_tensor = torch.empty(2, dtype=torch.float32)
torch.nanmean(input_data, dim=1, keepdim=False, out=out_tensor)
assert torch.equal(out_tensor, result)