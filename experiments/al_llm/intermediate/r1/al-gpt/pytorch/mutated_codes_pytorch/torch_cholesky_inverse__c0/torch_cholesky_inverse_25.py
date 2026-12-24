import torch

dtype = torch.float64
A = torch.tensor([[5.0, 1.0, 0.5], [1.0, 4.0, 0.25], [0.5, 0.25, 3.0]], dtype=dtype)
L = torch.linalg.cholesky(A)
U = L.mT
inverse = torch.cholesky_inverse(U, upper=True)
expected = torch.linalg.inv(A)
assert inverse.dtype == dtype
assert inverse.shape == (3, 3)
assert torch.allclose(inverse, expected, atol=1e-12, rtol=1e-12)
assert torch.allclose(A @ inverse, torch.eye(3, dtype=dtype), atol=1e-12, rtol=1e-12)

assert torch.allclose(U.mT @ U, A, atol=1e-12, rtol=1e-12)
out = torch.empty_like(A)
returned = torch.cholesky_inverse(U, upper=True, out=out)
assert returned.shape == A.shape
assert torch.allclose(out, expected, atol=1e-12, rtol=1e-12)
print("float64 upper ok")
