import torch
A = torch.tensor([[6.0, 2.0], [2.0, 5.0]], dtype=torch.float32)
U = torch.linalg.cholesky(A, upper=True)
result = torch.cholesky_inverse(U, upper=True)
expected = torch.linalg.inv(A)
assert result.shape == A.shape
assert result.dtype == A.dtype
assert torch.allclose(result, expected, atol=1e-6, rtol=1e-6)
assert torch.allclose(result, result.T, atol=1e-6)
assert torch.allclose(U.T @ U, A, atol=1e-6)
assert torch.count_nonzero(torch.tril(U, diagonal=-1)) == 0
assert torch.all(torch.diagonal(U) > 0)
identity = A @ result
assert torch.allclose(identity, torch.eye(2), atol=1e-6)
out = torch.empty_like(A)
returned = torch.cholesky_inverse(U, upper=True, out=out)
assert returned.data_ptr() == out.data_ptr()
assert torch.allclose(out, expected, atol=1e-6)
assert torch.isfinite(result).all()
print("upper-triangular inverse test passed")
