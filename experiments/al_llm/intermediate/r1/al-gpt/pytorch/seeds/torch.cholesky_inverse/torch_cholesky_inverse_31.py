import torch
U = torch.tensor([[[2.0, 0.5], [0.0, 1.5]], [[3.0, -1.0], [0.0, 2.0]]], dtype=torch.float64)
L = U.transpose(-2, -1)
result = torch.cholesky_inverse(L, upper=False)
A = L @ L.transpose(-2, -1)
expected = torch.linalg.inv(A)
assert not L.is_contiguous()
assert result.shape == (2, 2, 2)
assert result.shape[:-2] == L.shape[:-2]
assert torch.allclose(result, expected, atol=1e-10, rtol=1e-9)
assert torch.allclose(A @ result, torch.eye(2, dtype=L.dtype).expand_as(A), atol=1e-9, rtol=1e-9)
assert torch.allclose(result, result.transpose(-2, -1), atol=1e-10, rtol=1e-9)
assert torch.all(torch.linalg.eigvalsh(result) > 0)
assert torch.allclose(torch.linalg.cholesky(A), L, atol=1e-10, rtol=1e-9)
assert result.dtype == L.dtype
assert result.device == L.device
assert torch.allclose(result[0], torch.linalg.inv(A[0]), atol=1e-10, rtol=1e-9)
assert torch.allclose(result[1], torch.linalg.inv(A[1]), atol=1e-10, rtol=1e-9)
assert result.numel() == 8
