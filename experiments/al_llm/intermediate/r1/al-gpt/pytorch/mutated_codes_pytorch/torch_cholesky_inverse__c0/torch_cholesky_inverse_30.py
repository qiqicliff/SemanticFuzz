import torch
L = torch.tensor([[[[2.0, 0.0], [1.0, 3.0]]], [[[1.5, 0.0], [0.25, 2.0]]]], dtype=torch.float32)
result = torch.cholesky_inverse(L, upper=False)
A = L @ L.transpose(-2, -1)
expected = torch.linalg.inv(A)
assert L.shape == (2, 1, 2, 2)
assert result.shape == (2, 1, 2, 2)
assert result.shape[:-2] == L.shape[:-2]
assert torch.allclose(result, expected, atol=1e-6, rtol=1e-5)
assert torch.allclose(A @ result, torch.eye(2).expand_as(A), atol=1e-5, rtol=1e-5)
assert torch.allclose(result, result.transpose(-2, -1), atol=1e-6, rtol=1e-5)
assert torch.all(torch.linalg.eigvalsh(result) > 0)
assert torch.allclose(result[0, 0], torch.linalg.inv(A[0, 0]), atol=1e-6, rtol=1e-5)
assert torch.allclose(result[1, 0], torch.linalg.inv(A[1, 0]), atol=1e-6, rtol=1e-5)
assert result.dtype == L.dtype
assert result.device == L.device
assert torch.all(torch.isfinite(result))
assert torch.allclose(torch.linalg.cholesky(A), L, atol=1e-6, rtol=1e-5)
assert result.numel() == 8
