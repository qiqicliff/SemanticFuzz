import torch
dtype = torch.float32
matrix = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=dtype)
factor = torch.linalg.cholesky(matrix)
inverse = torch.cholesky_inverse(factor)
expected = torch.linalg.inv(matrix)
assert inverse.dtype == dtype
assert inverse.shape == matrix.shape
assert torch.allclose(inverse, expected)
assert torch.allclose(inverse, inverse.transpose(-2, -1))
identity = matrix @ inverse
assert torch.allclose(identity, torch.eye(2, dtype=dtype), atol=1e-6)
out = torch.empty_like(matrix)
returned = torch.cholesky_inverse(factor, out=out)
assert returned.data_ptr() == out.data_ptr()
assert torch.allclose(out, expected)
upper = factor.transpose(-2, -1).contiguous()
upper_inverse = torch.cholesky_inverse(upper, upper=True)
assert torch.allclose(upper_inverse, expected)
assert torch.isfinite(upper_inverse).all()
print("float32 lower/upper and out checks passed")
