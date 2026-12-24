import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float64)
matrix = L @ L.T
inverse = torch.cholesky_inverse(L)
expected = torch.linalg.inv(matrix)
assert inverse.shape == (2, 2)
assert inverse.dtype == torch.float64
assert torch.allclose(inverse, expected)
assert torch.allclose(inverse, inverse.T)
identity = matrix @ inverse
assert torch.allclose(identity, torch.eye(2, dtype=matrix.dtype))
diagonal = torch.diagonal(inverse)
assert torch.all(diagonal > 0)
assert torch.isfinite(inverse).all()
modified = torch.cholesky_inverse(L, upper=False)
assert torch.allclose(modified, inverse)
assert torch.linalg.det(matrix) > 0
assert torch.allclose(matrix @ modified, torch.eye(2, dtype=L.dtype))
print("lower-triangular case passed")
