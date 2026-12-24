import torch

# 实数矩阵测试
L_real = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
result_real = torch.cholesky_inverse(L_real)
assert result_real.shape == L_real.shape
assert result_real.dtype == L_real.dtype

# 复数矩阵测试
L_complex = torch.tensor([[2.0 + 1.0j, 0.0], [1.0 + 1.0j, 2.0 + 0.5j]], dtype=torch.complex64)
result_complex = torch.cholesky_inverse(L_complex)
assert result_complex.shape == L_complex.shape
assert result_complex.dtype == L_complex.dtype

# upper=True 测试（实数）
L_upper = torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float32)
result_upper = torch.cholesky_inverse(L_upper, upper=True)
assert result_upper.shape == L_upper.shape

# upper=False 测试（复数）
result_lower = torch.cholesky_inverse(L_complex, upper=False)
assert result_lower.shape == L_complex.shape

# out 参数测试
out_tensor = torch.empty_like(L_real)
torch.cholesky_inverse(L_real, out=out_tensor)
assert out_tensor.shape == L_real.shape
assert torch.equal(out_tensor, torch.cholesky_inverse(L_real))  # 仅当文档明确保证确定性时使用等值断言