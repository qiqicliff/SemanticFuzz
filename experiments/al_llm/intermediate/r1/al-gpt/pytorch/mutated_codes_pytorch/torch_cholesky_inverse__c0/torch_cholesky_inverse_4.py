import torch
dtype = torch.float32
L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=dtype)
result = torch.cholesky_inverse(L)
A = L @ L.T
expected = torch.linalg.inv(A)
assert result.shape == (2, 2)
assert result.dtype == dtype
assert result.device == L.device
assert torch.allclose(result, expected)
assert torch.allclose(result, result.T)
assert torch.isfinite(result).all()
assert torch.allclose(result @ A, torch.eye(2, dtype=dtype))
assert torch.allclose(A @ result, torch.eye(2, dtype=dtype))
assert torch.allclose(torch.linalg.cholesky(A), L)
assert torch.allclose(result, torch.linalg.inv(A))
assert torch.linalg.det(A) > 0
assert torch.allclose(L @ L.T, A)
assert torch.equal(L, torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=dtype))
