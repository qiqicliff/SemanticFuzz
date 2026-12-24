import torch
dtype = torch.complex128
U = torch.tensor([[2 + 0j, 1 + 1j], [0 + 0j, 3 + 0j]], dtype=dtype)
original = U.clone()
out = torch.empty((2, 2), dtype=dtype)
result = torch.cholesky_inverse(U, upper=True, out=out)
A = U.mH @ U
expected = torch.linalg.inv(A)
identity = torch.eye(2, dtype=dtype)
assert result is out
assert result.shape == (2, 2)
assert result.dtype == dtype
assert result.device == U.device
assert torch.allclose(result, expected)
assert torch.allclose(result, result.mH)
assert torch.isfinite(result).all()
assert torch.allclose(result @ A, identity)
assert torch.allclose(A @ result, identity)
assert torch.allclose(torch.linalg.cholesky(A, upper=True), U)
assert torch.equal(U, original)
assert torch.allclose(U.mH @ U, A)
assert torch.allclose(result, torch.linalg.inv(U.mH @ U))
