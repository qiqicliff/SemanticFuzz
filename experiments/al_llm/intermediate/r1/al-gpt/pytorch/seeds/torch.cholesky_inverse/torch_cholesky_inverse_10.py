import torch

A = torch.tensor([[6.0, 2.0], [2.0, 3.0]], dtype=torch.float32)
U = torch.linalg.cholesky(A, upper=True)
result = torch.cholesky_inverse(U, upper=True)
expected = torch.linalg.inv(A)

assert U.shape == (2, 2)
assert torch.allclose(U, torch.triu(U))
assert result.shape == A.shape
assert result.dtype == A.dtype
assert torch.allclose(result, expected, atol=1e-6)
assert torch.allclose(result @ A, torch.eye(2), atol=1e-6)
assert torch.allclose(A @ result, torch.eye(2), atol=1e-6)
assert torch.allclose(result, result.T, atol=1e-7)
assert torch.isfinite(result).all()
print(result)
