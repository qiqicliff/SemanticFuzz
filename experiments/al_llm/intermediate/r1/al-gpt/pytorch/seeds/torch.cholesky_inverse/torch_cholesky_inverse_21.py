import torch
U = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64)
out = torch.empty((2, 2), dtype=torch.float64)
returned = torch.cholesky_inverse(U, upper=True, out=out)
matrix = U.T @ U
expected = torch.linalg.inv(matrix)
torch.testing.assert_close(returned, expected)
assert returned is out
assert returned.shape == (2, 2)
assert returned.dtype == torch.float64
assert torch.isfinite(returned).all()
identity = torch.eye(2, dtype=torch.float64)
torch.testing.assert_close(matrix @ returned, identity)
assert torch.allclose(returned, returned.T)
assert torch.linalg.det(matrix) > 0
assert torch.linalg.norm(matrix @ returned - identity) < 1e-10
assert torch.all(torch.diag(returned) > 0)
print(returned)
print("passed")
