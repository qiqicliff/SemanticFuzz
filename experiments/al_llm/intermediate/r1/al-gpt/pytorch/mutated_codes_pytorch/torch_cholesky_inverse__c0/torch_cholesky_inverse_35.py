import torch
A = torch.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, -0.25], [0.5, -0.25, 2.0]], dtype=torch.float32)
L = torch.linalg.cholesky(A)
L_before = L.clone()
result = torch.cholesky_inverse(L, upper=False)
expected = torch.linalg.inv(A)
assert L.shape == (3, 3)
assert result.shape == A.shape
assert torch.allclose(L @ L.T, A, atol=1e-6, rtol=1e-6)
assert torch.allclose(result, expected, atol=1e-6, rtol=1e-6)
assert torch.allclose(A @ result, torch.eye(3), atol=1e-6, rtol=1e-6)
assert torch.allclose(result @ A, torch.eye(3), atol=1e-6, rtol=1e-6)
assert torch.allclose(result, result.T, atol=1e-6, rtol=1e-6)
assert torch.equal(L, L_before)
assert torch.isfinite(result).all()
assert torch.linalg.slogdet(result).sign > 0
assert (torch.diagonal(result) > 0).all
assert result.dtype == torch.float32
