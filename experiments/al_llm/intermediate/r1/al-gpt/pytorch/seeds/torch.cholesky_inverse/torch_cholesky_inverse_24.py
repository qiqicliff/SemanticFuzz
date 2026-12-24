import torch

dtype = torch.float32
A = torch.tensor([[4.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 2.0]], dtype=dtype)
L = torch.linalg.cholesky(A)
inverse = torch.cholesky_inverse(L, upper=False)
expected = torch.linalg.inv(A)
assert inverse.dtype == dtype
assert inverse.shape == A.shape
assert torch.allclose(inverse, expected, atol=1e-5, rtol=1e-5)
assert torch.allclose(A @ inverse, torch.eye(3, dtype=dtype), atol=1e-5, rtol=1e-5)

v = torch.tensor([1.0, 2.0, -1.0], dtype=dtype)
quadratic = v @ inverse @ v
assert quadratic > 0

out = torch.empty_like(A)
returned = torch.cholesky_inverse(L, upper=False, out=out)
assert returned.data_ptr() == out.data_ptr()
assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)
print("float32 lower ok")
