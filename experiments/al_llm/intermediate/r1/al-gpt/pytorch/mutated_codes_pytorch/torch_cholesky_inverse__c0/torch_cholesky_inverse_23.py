import torch
L = torch.tensor([[2.0 + 0.0j, 0.0 + 0.0j], [1.0 + 1.0j, 3.0 + 0.0j]], dtype=torch.complex128)
matrix = L @ L.mH
result = torch.cholesky_inverse(L)
expected = torch.linalg.inv(matrix)
torch.testing.assert_close(result, expected)
assert result.shape == (2, 2)
assert result.dtype == torch.complex128
assert torch.isfinite(result).all()
assert torch.allclose(result, result.mH)
identity = torch.eye(2, dtype=torch.complex128)
torch.testing.assert_close(matrix @ result, identity)
eigenvalues = torch.linalg.eigvalsh(result)
assert torch.all(eigenvalues > 0)
assert torch.linalg.norm(matrix @ result - identity) < 1e-10
torch.testing.assert_close(result.diagonal().imag, torch.zeros(2, dtype=torch.float64))
print(result)
print("passed")
