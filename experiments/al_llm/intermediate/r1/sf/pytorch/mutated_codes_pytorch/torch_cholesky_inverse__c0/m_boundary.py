import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
result = torch.cholesky_inverse(L)
assert result.shape == L.shape
assert result.dtype == L.dtype
assert not torch.isnan(result).any()
assert not torch.isinf(result).any()

L_upper = torch.triu(torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float32))
result_upper = torch.cholesky_inverse(L_upper, upper=True)
assert result_upper.shape == L_upper.shape
assert result_upper.dtype == L_upper.dtype
assert not torch.isnan(result_upper).any()
assert not torch.isinf(result_upper).any()

L_3d = torch.tensor([[[2.0, 0.0], [1.0, 2.0]], [[3.0, 0.0], [1.5, 2.0]]], dtype=torch.float32)
result_3d = torch.cholesky_inverse(L_3d)
assert result_3d.shape == L_3d.shape
assert result_3d.dtype == L_3d.dtype
assert not torch.isnan(result_3d).any()
assert not torch.isinf(result_3d).any()

# Boundary value mutations
L_inf = torch.tensor([[float('inf'), 0.0], [1.0, float('inf')]], dtype=torch.float32)
result_inf = torch.cholesky_inverse(L_inf)
assert result_inf.shape == L_inf.shape
assert result_inf.dtype == L_inf.dtype

L_nan = torch.tensor([[float('nan'), 0.0], [1.0, 2.0]], dtype=torch.float32)
result_nan = torch.cholesky_inverse(L_nan)
assert result_nan.shape == L_nan.shape
assert result_nan.dtype == L_nan.dtype

L_zero = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
result_zero = torch.cholesky_inverse(L_zero)
assert result_zero.shape == L_zero.shape
assert result_zero.dtype == L_zero.dtype

L_neg_one = torch.tensor([[-1.0, 0.0], [1.0, -1.0]], dtype=torch.float32)
result_neg_one = torch.cholesky_inverse(L_neg_one)
assert result_neg_one.shape == L_neg_one.shape
assert result_neg_one.dtype == L_neg_one.dtype

L_upper_inf = torch.triu(torch.tensor([[float('inf'), 1.0], [0.0, float('inf')]], dtype=torch.float32))
result_upper_inf = torch.cholesky_inverse(L_upper_inf, upper=True)
assert result_upper_inf.shape == L_upper_inf.shape
assert result_upper_inf.dtype == L_upper_inf.dtype

L_upper_nan = torch.triu(torch.tensor([[float('nan'), 1.0], [0.0, 2.0]], dtype=torch.float32))
result_upper_nan = torch.cholesky_inverse(L_upper_nan, upper=True)
assert result_upper_nan.shape == L_upper_nan.shape
assert result_upper_nan.dtype == L_upper_nan.dtype

L_3d_inf = torch.tensor([[[float('inf'), 0.0], [1.0, float('inf')]], [[3.0, 0.0], [1.5, 2.0]]], dtype=torch.float32)
result_3d_inf = torch.cholesky_inverse(L_3d_inf)
assert result_3d_inf.shape == L_3d_inf.shape
assert result_3d_inf.dtype == L_3d_inf.dtype

L_3d_nan = torch.tensor([[[2.0, 0.0], [1.0, 2.0]], [[float('nan'), 0.0], [1.5, 2.0]]], dtype=torch.float32)
result_3d_nan = torch.cholesky_inverse(L_3d_nan)
assert result_3d_nan.shape == L_3d_nan.shape
assert result_3d_nan.dtype == L_3d_nan.dtype
