import torch
L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
result = torch.cholesky_inverse(L)
matrix = L @ L.T
expected = torch.linalg.inv(matrix)
torch.testing.assert_close(result, expected)
assert result.shape == (2, 2)
assert result.dtype == torch.float32
assert torch.isfinite(result).all()
identity = torch.eye(2, dtype=torch.float32)
torch.testing.assert_close(matrix @ result, identity)
assert torch.allclose(result, result.T)
assert torch.all(torch.diag(result) > 0)
residual = matrix @ result - identity
assert torch.linalg.norm(residual) < 1e-6
assert torch.linalg.det(matrix) > 0
print(result)
print("passed")
