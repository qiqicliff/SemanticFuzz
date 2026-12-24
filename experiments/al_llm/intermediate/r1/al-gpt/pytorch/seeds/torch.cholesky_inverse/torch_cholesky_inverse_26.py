import torch

dtype = torch.complex64
M = torch.tensor([[1 + 1j, 0.5 - 0.25j], [0.25 + 0.5j, 2 - 0.5j]], dtype=dtype)
A = M @ M.mH + torch.eye(2, dtype=dtype)
L = torch.linalg.cholesky(A)
inverse = torch.cholesky_inverse(L, upper=False)
expected = torch.linalg.inv(A)
assert inverse.dtype == dtype
assert torch.allclose(inverse, expected, atol=1e-5, rtol=1e-5)
assert torch.allclose(A @ inverse, torch.eye(2, dtype=dtype), atol=1e-5, rtol=1e-5)
assert torch.allclose(inverse, inverse.mH, atol=1e-5, rtol=1e-5)

probe = torch.tensor([1 + 0.5j, -0.5 + 1j], dtype=dtype)
value = probe.mH @ inverse @ probe
assert value.real > 0
assert torch.abs(value.imag) < 1e-5
out = torch.empty_like(A)
torch.cholesky_inverse(L, upper=False, out=out)
assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)
print("complex64 lower ok")
