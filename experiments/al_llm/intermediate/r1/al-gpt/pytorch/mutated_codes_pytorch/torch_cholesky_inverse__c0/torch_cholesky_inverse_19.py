import torch
L = torch.tensor([[3.0, 0.0, 0.0], [1.0, 2.0, 0.0], [-1.0, 0.5, 1.5]], dtype=torch.float64)
A = L @ L.T
out = torch.empty_like(L)
result = torch.cholesky_inverse(L, out=out)
expected = torch.linalg.inv(A)
torch.testing.assert_close(result, expected)
torch.testing.assert_close(out, expected)
torch.testing.assert_close(A @ result, torch.eye(3, dtype=torch.float64))
assert result is out
assert result.shape == (3, 3)
assert result.dtype == torch.float64
assert torch.isfinite(result).all()
assert torch.allclose(result, result.T)
assert torch.all(torch.linalg.eigvalsh(result) > 0)
assert torch.linalg.det(result) > 0
assert torch.allclose(result @ A, torch.eye(3, dtype=torch.float64))
assert torch.allclose(torch.cholesky_inverse(L), expected)
assert torch.allclose(out, out.T)
