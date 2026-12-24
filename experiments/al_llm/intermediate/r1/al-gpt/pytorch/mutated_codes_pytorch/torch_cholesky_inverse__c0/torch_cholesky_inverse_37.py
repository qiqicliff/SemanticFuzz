import torch

U = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float32)
matrix = U.T @ U
inverse = torch.cholesky_inverse(U, upper=True)
expected = torch.linalg.inv(matrix)
assert torch.allclose(inverse, expected)
assert inverse.shape == (2, 2)
assert inverse.dtype == torch.float32
assert torch.allclose(inverse, inverse.T)
identity = matrix @ inverse
assert torch.allclose(identity, torch.eye(2, dtype=matrix.dtype))
assert torch.all(torch.diagonal(inverse) > 0)
assert torch.isfinite(inverse).all()
lower_factor = torch.linalg.cholesky(matrix)
lower_inverse = torch.cholesky_inverse(lower_factor)
assert torch.allclose(lower_inverse, inverse)
assert torch.allclose(matrix @ inverse, torch.eye(2, dtype=U.dtype))
assert torch.linalg.det(matrix) > 0
print("upper-triangular case passed")
