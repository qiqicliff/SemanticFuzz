import torch
torch.manual_seed(0)
L = torch.tensor([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-1.0, 0.5, 2.0]], dtype=torch.float32)
L_before = L.clone()
result = torch.cholesky_inverse(L)
A = L @ L.T
expected = torch.linalg.inv(A)
assert result.shape == (3, 3)
assert result.dtype == L.dtype
assert result.device == L.device
assert torch.allclose(result, expected, atol=1e-6, rtol=1e-6)
assert torch.allclose(result, result.T, atol=1e-6, rtol=1e-6)
assert torch.allclose(A @ result, torch.eye(3), atol=1e-6, rtol=1e-6)
assert torch.equal(L, L_before)
assert torch.isfinite(result).all()
assert (torch.diagonal(result) > 0).all()
assert torch.linalg.slogdet(result).sign > 0
assert not result.requires_grad
