import torch
L = torch.tensor([[[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.5, -1.0, 2.0]], [[1.5, 0.0, 0.0], [-0.2, 2.0, 0.0], [1.0, 0.3, 2.5]]], dtype=torch.float32)
result = torch.cholesky_inverse(L)
A = L @ L.transpose(-2, -1)
expected = torch.linalg.inv(A)
assert result.shape == (2, 3, 3)
assert result.dtype == L.dtype
assert result.device == L.device
assert torch.allclose(result, expected, atol=1e-6, rtol=1e-5)
assert torch.all(torch.isfinite(result))
identity = torch.eye(3, dtype=L.dtype)
assert torch.allclose(A @ result, identity.expand_as(A), atol=1e-5, rtol=1e-5)
assert torch.allclose(result @ A, identity.expand_as(A), atol=1e-5, rtol=1e-5)
assert torch.allclose(result, result.transpose(-2, -1), atol=1e-6, rtol=1e-5)
assert torch.all(torch.linalg.eigvalsh(result) > 0)
assert torch.allclose(torch.linalg.cholesky(A), L, atol=1e-6, rtol=1e-5)
assert result.shape[:-2] == L.shape[:-2]
assert result.shape[-2:] == L.shape[-2:]
assert result.numel() == 18
assert torch.allclose(result[0], torch.linalg.inv(A[0]), atol=1e-6, rtol=1e-5)
assert torch.allclose(result[1], torch.linalg.inv(A[1]), atol=1e-6, rtol=1e-5)
