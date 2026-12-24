import torch
L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
A = L @ L.T
result = torch.cholesky_inverse(L)
expected = torch.linalg.inv(A)
torch.testing.assert_close(result, expected)
torch.testing.assert_close(result, result.T)
identity = A @ result
torch.testing.assert_close(identity, torch.eye(2))
assert result.shape == (2, 2)
assert result.dtype == torch.float32
assert torch.isfinite(result).all()
assert torch.allclose(result[0, 1], result[1, 0])
assert result[0, 0] > 0
assert result[1, 1] > 0
assert torch.linalg.det(result) > 0
assert torch.allclose(result @ A, torch.eye(2))
assert not torch.equal(result, A)
