import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
result = torch.cholesky_inverse(L)
expected = torch.tensor([[5.0, -2.0], [-2.0, 4.0]], dtype=torch.float32) / 16
A = L @ L.T

assert result.shape == (2, 2)
assert result.dtype == L.dtype
assert torch.allclose(result, expected, atol=1e-6)
assert torch.allclose(result @ A, torch.eye(2), atol=1e-6)
assert torch.allclose(A @ result, torch.eye(2), atol=1e-6)
assert torch.allclose(result, result.T, atol=1e-7)
assert torch.isfinite(result).all()
assert torch.allclose(torch.linalg.inv(A), result, atol=1e-6)
assert torch.allclose(torch.cholesky_inverse(L), result)
print(result)
