import torch

L = torch.tensor([[3.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
out = torch.empty_like(L)
returned = torch.cholesky_inverse(L, out=out)
A = L @ L.T
expected = torch.linalg.inv(A)

assert returned is out
assert out.shape == L.shape
assert out.dtype == L.dtype
assert torch.allclose(out, expected, atol=1e-6)
assert torch.allclose(out @ A, torch.eye(2), atol=1e-6)
assert torch.allclose(A @ out, torch.eye(2), atol=1e-6)
assert torch.allclose(out, out.T, atol=1e-7)
assert torch.isfinite(out).all()
print(out)
