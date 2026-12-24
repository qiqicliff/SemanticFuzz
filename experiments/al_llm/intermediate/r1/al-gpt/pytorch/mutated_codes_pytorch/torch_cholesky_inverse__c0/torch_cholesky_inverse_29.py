import torch
U = torch.tensor([[[2.0, 1.0, -0.5], [0.0, 3.0, 0.25], [0.0, 0.0, 1.5]], [[1.0, -0.2, 0.4], [0.0, 2.5, 0.7], [0.0, 0.0, 2.0]]], dtype=torch.float64)
out = torch.empty_like(U)
returned = torch.cholesky_inverse(U, upper=True, out=out)
A = U.transpose(-2, -1) @ U
expected = torch.linalg.inv(A)
assert returned is out
assert returned.shape == U.shape
assert returned.dtype == torch.float64
assert returned.is_contiguous()
assert torch.allclose(returned, expected, atol=1e-10, rtol=1e-9)
assert torch.allclose(A @ returned, torch.eye(3, dtype=U.dtype).expand_as(A), atol=1e-9, rtol=1e-9)
assert torch.allclose(returned, returned.transpose(-2, -1), atol=1e-10, rtol=1e-9)
assert torch.all(torch.linalg.eigvalsh(returned) > 0)
assert torch.equal(U, torch.triu(U))
assert returned.data_ptr() == out.data_ptr()
assert returned.shape[:-2] == U.shape[:-2]
assert torch.allclose(returned[0], torch.linalg.inv(A[0]), atol=1e-10, rtol=1e-9)
assert torch.allclose(returned[1], torch.linalg.inv(A[1]), atol=1e-10, rtol=1e-9)
