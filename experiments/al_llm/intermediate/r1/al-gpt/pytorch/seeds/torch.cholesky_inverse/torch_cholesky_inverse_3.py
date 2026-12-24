import torch
A = torch.tensor([[4 + 0j, 1 + 1j], [1 - 1j, 5 + 0j]], dtype=torch.complex128)
U = torch.linalg.cholesky(A, upper=True)
result = torch.cholesky_inverse(U, upper=True)
expected = torch.linalg.inv(A)
assert result.shape == (2, 2)
assert result.dtype == torch.complex128
assert torch.allclose(result, expected, atol=1e-10, rtol=1e-10)
assert torch.allclose(result, result.mH, atol=1e-10)
assert torch.allclose(U.mH @ U, A, atol=1e-10)
assert torch.count_nonzero(torch.tril(U, diagonal=-1)) == 0
identity = A @ result
assert torch.allclose(identity, torch.eye(2, dtype=A.dtype), atol=1e-10)
assert torch.all(torch.diagonal(U).real > 0)
out = torch.empty_like(A)
returned = torch.cholesky_inverse(U, upper=True, out=out)
assert returned.data_ptr() == out.data_ptr()
assert torch.allclose(out, expected, atol=1e-10)
assert torch.isfinite(result).all()
print("complex Hermitian inverse test passed")
