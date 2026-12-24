import torch

U = torch.tensor([[2.0 + 0.0j, 1.0 - 2.0j], [0.0 + 0.0j, 3.0 + 0.0j]], dtype=torch.complex64)
expected = torch.linalg.inv(U.mH @ U)
result = torch.cholesky_inverse(U, upper=True)
assert result.shape == (2, 2)
assert result.dtype == torch.complex64
assert torch.allclose(result, expected, atol=1e-6, rtol=1e-6)
assert torch.allclose(result, result.mH, atol=1e-6, rtol=1e-6)
assert torch.isfinite(result).all()
assert result.imag.abs().max() > 0
assert torch.allclose(result @ (U.mH @ U), torch.eye(2, dtype=U.dtype), atol=1e-6, rtol=1e-6)

U3 = torch.tensor([[2.0 + 0.0j, -1.0 + 1.0j, 0.5 + 0.0j], [0.0 + 0.0j, 3.0 + 0.0j, 1.0 - 1.0j], [0.0 + 0.0j, 0.0 + 0.0j, 4.0 + 0.0j]], dtype=torch.complex64)
expected3 = torch.linalg.inv(U3.mH @ U3)
out3 = torch.empty_like(U3)
result3 = torch.cholesky_inverse(U3, upper=True, out=out3)
assert result3 is out3
assert torch.allclose(result3, expected3, atol=1e-6, rtol=1e-6)
assert torch.allclose(result3, result3.mH, atol=1e-6, rtol=1e-6)
assert torch.allclose(result3 @ (U3.mH @ U3), torch.eye(3, dtype=U3.dtype), atol=1e-6, rtol=1e-6)
assert torch.isfinite(result3).all()
