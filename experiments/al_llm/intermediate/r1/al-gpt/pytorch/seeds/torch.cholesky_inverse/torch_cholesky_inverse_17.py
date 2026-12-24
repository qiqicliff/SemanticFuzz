import torch
U = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64)
A = U.T @ U
result = torch.cholesky_inverse(U, upper=True)
expected = torch.linalg.inv(A)
torch.testing.assert_close(result, expected)
torch.testing.assert_close(result, result.T)
torch.testing.assert_close(A @ result, torch.eye(2, dtype=torch.float64))
assert result.shape == (2, 2)
assert result.dtype == torch.float64
assert torch.isfinite(result).all()
assert torch.allclose(result[0, 1], result[1, 0])
assert torch.all(torch.linalg.eigvalsh(result) > 0)
assert torch.allclose(result @ A, torch.eye(2, dtype=torch.float64))
assert torch.linalg.det(result) > 0
assert torch.allclose(torch.cholesky_inverse(U, upper=True), result)
assert torch.allclose(U @ U.T, torch.tensor([[5.0, 3.0], [3.0, 9.0]], dtype=torch.float64))
assert torch.allclose(A, torch.tensor([[4.0, 2.0], [2.0, 10.0]], dtype=torch.float64))
