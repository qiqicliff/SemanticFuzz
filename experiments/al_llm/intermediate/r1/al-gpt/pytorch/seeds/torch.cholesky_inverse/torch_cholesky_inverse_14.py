import torch

L = torch.tensor([[2.0 + 0.0j, 0.0 + 0.0j], [1.0 + 2.0j, 3.0 + 0.0j]], dtype=torch.complex64)
expected = torch.linalg.inv(L @ L.mH)
result = torch.cholesky_inverse(L)
assert result.shape == (2, 2)
assert result.dtype == torch.complex64
assert torch.allclose(result, expected, atol=1e-6, rtol=1e-6)
assert torch.allclose(result, result.mH, atol=1e-6, rtol=1e-6)
assert torch.isfinite(result).all()
assert result.imag.abs().max() > 0
assert torch.allclose(result @ (L @ L.mH), torch.eye(2, dtype=L.dtype), atol=1e-6, rtol=1e-6)

L2 = torch.tensor([[4.0 + 0.0j, 0.0 + 0.0j], [-2.0 + 1.0j, 2.0 + 0.0j]], dtype=torch.complex64)
expected2 = torch.linalg.inv(L2 @ L2.mH)
result2 = torch.cholesky_inverse(L2, upper=False)
assert torch.allclose(result2, expected2, atol=1e-6, rtol=1e-6)
assert torch.allclose(result2, result2.mH, atol=1e-6, rtol=1e-6)
assert torch.allclose(result2 @ (L2 @ L2.mH), torch.eye(2, dtype=L2.dtype), atol=1e-6, rtol=1e-6)
assert torch.isfinite(result2).all()
assert torch.all(result2.diagonal().real > 0)
