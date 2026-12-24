import torch

L = torch.tensor([[2.0 + 0.0j, 0.0 + 0.0j], [1.0 + 1.0j, 2.0 + 0.0j]], dtype=torch.complex128)
matrix = L @ L.mH
inverse = torch.cholesky_inverse(L)
expected = torch.linalg.inv(matrix)
assert inverse.shape == (2, 2)
assert inverse.dtype == torch.complex128
assert torch.allclose(inverse, expected)
assert torch.allclose(inverse, inverse.mH)
identity = matrix @ inverse
eye = torch.eye(2, dtype=matrix.dtype)
assert torch.allclose(identity, eye)
assert torch.isfinite(inverse).all()
assert torch.all(torch.diagonal(inverse).real > 0)
assert torch.allclose(L @ L.mH, matrix)
upper = L.mH
upper_inverse = torch.cholesky_inverse(upper, upper=True)
assert torch.allclose(upper_inverse, inverse)
assert torch.allclose(matrix @ upper_inverse, eye)
print("complex Hermitian case passed")
