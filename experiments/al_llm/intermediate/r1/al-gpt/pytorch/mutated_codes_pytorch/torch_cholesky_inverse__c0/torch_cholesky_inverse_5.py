import torch
dtype = torch.float64
U = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=dtype)
original = U.clone()
result = torch.cholesky_inverse(U, upper=True)
A = U.T @ U
expected = torch.linalg.inv(A)
identity = torch.eye(2, dtype=dtype)
assert result.shape == (2, 2)
assert result.dtype == dtype
assert result.device == U.device
assert torch.allclose(result, expected)
assert torch.allclose(result, result.T)
assert torch.isfinite(result).all()
assert torch.allclose(result @ A, identity)
assert torch.allclose(A @ result, identity)
assert torch.allclose(torch.linalg.cholesky(A, upper=True), U)
assert torch.equal(U, original)
assert torch.linalg.det(A) > 0
assert torch.allclose(U.T @ U, A)
assert torch.allclose(result, torch.linalg.inv(U.T @ U))
