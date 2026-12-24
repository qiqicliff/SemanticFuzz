import torch

dtype = torch.complex128
M = torch.tensor([[2 + 0.5j, 0.25 - 1j], [1 + 0.25j, 1.5 - 0.5j]], dtype=dtype)
A = M @ M.mH + torch.eye(2, dtype=dtype)
L = torch.linalg.cholesky(A)
U = L.mH
inverse = torch.cholesky_inverse(U, upper=True)
expected = torch.linalg.inv(A)
assert inverse.dtype == dtype
assert torch.allclose(U.mH @ U, A, atol=1e-12, rtol=1e-12)
assert torch.allclose(inverse, expected, atol=1e-12, rtol=1e-12)
assert torch.allclose(A @ inverse, torch.eye(2, dtype=dtype), atol=1e-12, rtol=1e-12)

probe = torch.tensor([1 - 1j, 0.5 + 0.25j], dtype=dtype)
value = probe.mH @ inverse @ probe
assert value.real > 0
assert torch.abs(value.imag) < 1e-12
out = torch.empty_like(A)
result = torch.cholesky_inverse(U, upper=True, out=out)
assert result.data_ptr() == out.data_ptr()
assert torch.allclose(out, expected, atol=1e-12, rtol=1e-12)
print("complex128 upper ok")
