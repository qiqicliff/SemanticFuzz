import torch
U = torch.tensor([[2.0, 1.0, -0.5], [0.0, 3.0, 0.25], [0.0, 0.0, 1.5]], dtype=torch.float64)
U_before = U.clone()
out = torch.empty_like(U)
A = U.T @ U
expected = torch.linalg.inv(A)
result = torch.cholesky_inverse(U, upper=True, out=out)
assert result is out
assert result.shape == (3, 3)
assert result.dtype == torch.float64
assert torch.allclose(result, expected, atol=1e-12, rtol=1e-12)
assert torch.allclose(result, result.T, atol=1e-12, rtol=1e-12)
assert torch.allclose(A @ result, torch.eye(3, dtype=torch.float64), atol=1e-12, rtol=1e-12)
assert torch.equal(U, U_before)
assert torch.isfinite(result).all()
assert (torch.diagonal(result) > 0).all()
assert torch.linalg.slogdet(result).sign > 0
assert result.data_ptr() == out.data_ptr()
