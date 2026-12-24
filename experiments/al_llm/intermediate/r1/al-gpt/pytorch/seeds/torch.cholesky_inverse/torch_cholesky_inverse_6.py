import torch
dtype = torch.complex64
L = torch.tensor([[2 + 0j, 0 + 0j], [1 + 2j, 3 + 0j]], dtype=dtype)
original = L.clone()
result = torch.cholesky_inverse(L, upper=False)
A = L @ L.mH
expected = torch.linalg.inv(A)
identity = torch.eye(2, dtype=dtype)
assert result.shape == (2, 2)
assert result.dtype == dtype
assert result.device == L.device
assert torch.allclose(result, expected)
assert torch.allclose(result, result.mH)
assert torch.isfinite(result).all()
assert torch.allclose(result @ A, identity)
assert torch.allclose(A @ result, identity)
assert torch.allclose(torch.linalg.cholesky(A), L)
assert torch.equal(L, original)
assert torch.allclose(L @ L.mH, A)
assert torch.allclose(result, torch.linalg.inv(L @ L.mH))
