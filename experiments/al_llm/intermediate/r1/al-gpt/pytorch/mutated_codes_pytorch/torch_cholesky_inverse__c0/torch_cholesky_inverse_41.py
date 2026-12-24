import torch
dtype = torch.float64
matrices = torch.tensor([[[4.0, 1.0], [1.0, 3.0]], [[3.0, 0.5], [0.5, 2.0]]], dtype=dtype)
factors = torch.linalg.cholesky(matrices)
inverse = torch.cholesky_inverse(factors)
expected = torch.linalg.inv(matrices)
assert inverse.dtype == dtype
assert inverse.shape == matrices.shape
assert torch.allclose(inverse, expected, atol=1e-12, rtol=1e-12)
identity = torch.eye(2, dtype=dtype).expand_as(matrices)
assert torch.allclose(matrices @ inverse, identity, atol=1e-12, rtol=1e-12)
assert torch.allclose(inverse, inverse.mT, atol=1e-12, rtol=1e-12)
upper_factors = factors.mT.contiguous()
upper_inverse = torch.cholesky_inverse(upper_factors, upper=True)
assert torch.allclose(upper_inverse, expected, atol=1e-12, rtol=1e-12)
output = torch.empty_like(matrices)
returned = torch.cholesky_inverse(factors, out=output)
assert returned.data_ptr() == output.data_ptr()
assert torch.allclose(output, expected, atol=1e-12, rtol=1e-12)
assert torch.isfinite(output).all()
print("float64 batched checks passed")
