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

# SHAPE/DIMENSION mutation: change L to scalar (0D)
L_scalar = torch.tensor(4.0, dtype=torch.float32)
result_scalar = torch.cholesky_inverse(L_scalar)
assert result_scalar.shape == L_scalar.shape
assert result_scalar.dtype == L_scalar.dtype
assert not torch.isnan(result_scalar).any()
assert not torch.isinf(result_scalar).any()

# SHAPE/DIMENSION mutation: change L_3d to 4D with same total elements (2x2x2 -> 1x2x2x2)
L_4d = L_3d.unsqueeze(0)
result_4d = torch.cholesky_inverse(L_4d)
assert result_4d.shape == L_4d.shape
assert result_4d.dtype == L_4d.dtype
assert not torch.isnan(result_4d).any()
assert not torch.isinf(result_4d).any()

# SHAPE/DIMENSION mutation: use large square matrix [1024, 1024]
L_large = torch.eye(1024, dtype=torch.float32)
result_large = torch.cholesky_inverse(L_large)
assert result_large.shape == L_large.shape
assert result_large.dtype == L_large.dtype
assert not torch.isnan(result_large).any()
assert not torch.isinf(result_large).any()

# SHAPE/DIMENSION mutation: use empty shape [] (scalar equivalent, already covered but explicit)
L_empty = torch.tensor([], dtype=torch.float32)
try:
    result_empty = torch.cholesky_inverse(L_empty)
except Exception:
    pass  # Expected to fail, but we still call it to trigger boundary

# SHAPE/DIMENSION mutation: use non-square matrix (invalid for cholesky, but still call to test boundary)
L_non_square = torch.tensor([[2.0, 0.0, 1.0], [1.0, 2.0, 0.5]], dtype=torch.float32)
try:
    result_non_square = torch.cholesky_inverse(L_non_square)
except Exception:
    pass  # Expected to fail, but we still call it to trigger boundary
